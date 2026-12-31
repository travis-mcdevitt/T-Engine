"""Packed Glimmer fused gate/up projection at one prefill shape. No GPU calls."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["TVM_FFI_DISABLE_TORCH_C_DLPACK"]="1"
import tilelang as tl
import tilelang.language as T
from tvm.target import Target
from pathlib import Path
M,N,K=2048,39936,6656
LDT=2048
G=K//256

# Four warps. Each computes 32 tokens x 32 output columns.
# A word is 4 signed bytes. Both buffers permute each 64-byte span in the same way.
@T.prim_func
def mlp_glu(W:T.Tensor((N//16,K//64,8,16),"uint32"),
           X:T.Tensor((M,K//4),"uint32"),
           Scale:T.Tensor((N//16,G,8,4),"float16"),
           XS:T.Tensor((G,LDT),"float32"),
           Grid:T.Tensor((N,),"float32"),
           Amax:T.Tensor((M,),"float32"),
           Y:T.Tensor((M,N//2),"uint16"),
           Z:T.Tensor((M,),"int32")):
    with T.Kernel(N//64,M//64,threads=128) as (bn,bm):
        T.import_source('#include "glu_epilogue.cuh"')
        tx=T.get_thread_binding()
        lane=tx%32
        wr=tx//64
        wt=tx//32%2
        # Per-stage footprint: 2048 bytes of packed weights and 4096 bytes of activations.
        ws=T.alloc_shared((4,8,16),"uint32")
        xs=T.alloc_shared((64,16),"uint32")
        qa=T.alloc_local((4,),"uint32")
        qb=T.alloc_local((4,),"uint32")
        p=T.alloc_local((32,),"int32")
        f=T.alloc_local((32,),"int32")
        T.clear(f)
        for g in T.serial(G):
            T.clear(p)
            for s in T.serial(4):
                T.copy(X[bm*64:bm*64+64,g*64+s*16:g*64+s*16+16],xs)
                for tile,j,l in T.Parallel(4,8,16):
                    ws[tile,j,l]=W[bn*4+tile,g*4+s,j,l]
                T.sync_threads()
                for u in T.unroll(4):
                    for t in T.unroll(4):
                        qa[t]=xs[wt*32+t*8+lane//4,4*(lane%4)+u]
                    for r in T.unroll(2):
                        z=ws[wr*2+r,lane//4,4*(lane%4)+u]
                        qb[2*r]=z & T.uint32(252645135)
                        qb[2*r+1]=z & T.uint32(4042322160)
                    for i in T.unroll(4):
                        for j in T.unroll(4):
                            T.ptx_mma("int32","m8n8k16","row","col","int8","int8","int32",
                                  qa.data,i,qb.data,j,p.data,(i*4+j)*2,T.bool(False))
                T.sync_threads()
            for j in T.unroll(4):
                for e in T.unroll(2):
                    r=bn*64+wr*32+j*8+2*(lane%4)+e
                    a=T.cast(Scale[r//16,g,r%8,(j%2)*2],"float32")
                    o=T.cast(Scale[r//16,g,r%8,(j%2)*2+1],"float32")
                    for i in T.unroll(4):
                        t=bm*64+wt*32+i*8+lane//4
                        idx=(i*4+j)*2+e
                        f[idx]=f[idx]+T.call_extern("int32","group_term",p[idx],XS[g,t],a,o,r%16)
        # A four-lane group owns one token and 16 post-SiLU columns.
        mx=T.alloc_local((1,),"int32")
        for i in T.unroll(4):
            t=bm*64+wt*32+i*8+lane//4
            mx[0]=0
            for j in T.unroll(2):
                for e in T.unroll(2):
                    r=bn*64+wr*32+j*16+2*(lane%4)+e
                    u=(i*4+j*2)*2+e
                    v=T.call_extern("uint16","to_glu",f[u],f[u+2],Grid[r],Grid[r+8],Amax[t])
                    Y[t,(r//16)*8+r%8]=v
                    # abs(BF16) as nonnegative FP32 bits. Same integer atomic as gl::raise.
                    mx[0]=T.max(mx[0],(T.cast(v,"int32") & 32767) << 16)
            mx[0]=T.max(mx[0],T.shfl_xor(mx[0],1))
            mx[0]=T.max(mx[0],T.shfl_xor(mx[0],2))
            if lane%4==0:
                T.atomic_max(Z[t],mx[0])

if __name__=="__main__":
    print("TileLang",tl.__version__)
    with Target({"kind":"cuda","arch":"sm_75"}) as target:
        out=tl.lower(mlp_glu,target=target,enable_host_codegen=False,enable_device_compile=False)
    Path("src/models/glimmer/mlp_glu.cu").write_text("\n".join(line.rstrip() for line in out.kernel_source.splitlines()).rstrip()+"\n", encoding="utf8", newline="\n")
    print("mlp_glu.cu",len(out.kernel_source))
