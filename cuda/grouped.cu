#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
#if defined(_WIN32)
#define SM75_EXPORT __declspec(dllexport)
#else
#define SM75_EXPORT __attribute__((visibility("default")))
#endif
using H = cutlass::half_t;
template<int M> using Attn=PyTorchMemEffAttention::AttentionKernel<H,cutlass::arch::Sm75,true,M,128,128,false,true>;

// Decode Q head within each group of four. Keep K and V shared, write BLHD directly.
// Optional shared additive bias [1,1,L,L] uses aligned row pitch. CUTLASS offsets query_start.
template<int M,bool PACKED,int MINBLOCKS>
__global__ void __launch_bounds__(Attn<M>::kNumThreads,MINBLOCKS)
krea_gqa(typename Attn<M>::Params p) {
    const int L=p.num_keys;
    const int first=blockIdx.x*M;
    const int h=blockIdx.y;
    const int kv=h>>2;
    p.query_ptr+=(h*L+first)*128;
    p.key_ptr+=kv*L*128;
    p.value_ptr+=kv*(PACKED?L*128:128);
    p.output_ptr+=(first*48+h)*128;
    p.num_queries=L-first;
    p.q_strideM=p.k_strideM=128;
    p.v_strideM=PACKED?128:1536;
    p.o_strideM=6144;
    p.head_dim=p.head_dim_value=128;
    p.custom_mask_type=0;
    p.causal_diagonal_offset=0;
    p.window_size=0;
    p.scale=0.08838834764831844f;
    p.logsumexp_ptr=nullptr;
    p.output_accum_ptr=(float*)p.output_ptr;
    Attn<M>::attention_kernel(p);
}
template<int M,bool PACKED,int B>
int launch(const void* q,const void* k,const void* v,void* out,int L,cudaStream_t stream,const void* bias,int pitch) {
    typename Attn<M>::Params p{};
    p.query_ptr=(const H*)q; p.key_ptr=(const H*)k; p.value_ptr=(const H*)v;
    p.attn_bias_ptr=(const H*)bias; p.bias_strideM=pitch;
    p.output_ptr=(H*)out; p.num_keys=L; p.num_keys_absolute=L; p.num_heads=48; p.num_batches=1;
    constexpr int sz=sizeof(typename Attn<M>::SharedStorage);
    if(!q) return sz;
    if(sz>49152){
        static const auto err=cudaFuncSetAttribute(krea_gqa<M,PACKED,B>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
        if(err!=cudaSuccess)return int(err);
    }
    krea_gqa<M,PACKED,B><<<dim3((L+M-1)/M,48),dim3(32,Attn<M>::kNumWarpsPerBlock),sz,stream>>>(p);
    return int(cudaGetLastError());
}

extern "C" SM75_EXPORT int grouped(const void* q,const void* k,const void* v,void* out,
    int L,cudaStream_t stream,const void* bias,int pitch) {
    if(!q||!k||!v||!out||L<2||L>16384)return -1;
    if(bias && (pitch<L || (pitch%8)!=0))return -2;
    return launch<128,false,1>(q,k,v,out,L,stream,bias,pitch);
}
