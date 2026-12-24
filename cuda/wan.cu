#include <cuda_runtime.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
#if defined(_WIN32)
#define SM75_EXPORT __declspec(dllexport)
#else
#define SM75_EXPORT __attribute__((visibility("default")))
#endif
using H = cutlass::half_t;
template<int M> using Attn=PyTorchMemEffAttention::AttentionKernel<H,cutlass::arch::Sm75,true,M,128,128,false,true>;

// Inputs and output use the native WAN layout [1, sequence, heads, 128].
// Adjacent CTAs share K/V tiles for one head. Keep 128-key reductions.
template<int M,int layout>
__global__ void __launch_bounds__(Attn<M>::kNumThreads,1)
wan_attention(typename Attn<M>::Params p) {
    const int first=blockIdx.x*M;
    const int head=blockIdx.y*128;
    const int pitch=p.num_heads*128;
    p.query_ptr+=first*pitch+head;
    p.key_ptr+=head*((layout&1)?p.num_keys:1);
    p.value_ptr+=head*((layout&2)?p.num_keys:1);
    p.output_ptr+=first*pitch+head;
    p.num_queries-=first;
    p.q_strideM=p.o_strideM=pitch;
    p.k_strideM=(layout&1)?128:pitch;
    p.v_strideM=(layout&2)?128:pitch;
    p.head_dim=p.head_dim_value=128;
    p.custom_mask_type=0;
    p.causal_diagonal_offset=0;
    p.window_size=0;
    p.scale=0.08838834764831844f;
    p.attn_bias_ptr=nullptr;
    p.logsumexp_ptr=nullptr;
    p.output_accum_ptr=(float*)p.output_ptr;
    Attn<M>::attention_kernel(p);
}

template<int M,int layout>
int launch(const void* q,const void* k,const void* v,void* out,
           int lq,int lk,int heads,cudaStream_t stream) {
    typename Attn<M>::Params p{};
    p.query_ptr=(const H*)q; p.key_ptr=(const H*)k; p.value_ptr=(const H*)v;
    p.output_ptr=(H*)out; p.num_queries=lq; p.num_keys=lk;
    p.num_keys_absolute=lk; p.num_heads=heads; p.num_batches=1;
    constexpr int sz=sizeof(typename Attn<M>::SharedStorage);
    if(sz>49152){
        static const auto err=cudaFuncSetAttribute(wan_attention<M,layout>,cudaFuncAttributeMaxDynamicSharedMemorySize,sz);
        if(err!=cudaSuccess)return int(err);
    }
    wan_attention<M,layout><<<dim3((lq+M-1)/M,heads),dim3(32,Attn<M>::kNumWarpsPerBlock),sz,stream>>>(p);
    return int(cudaGetLastError());
}
extern "C" SM75_EXPORT int wan(const void* q,const void* k,const void* v,void* out,
    int lq,int lk,int heads,int tile,cudaStream_t stream) {
    if(!q||!k||!v||!out||lq<2||lq>32768||lk<1||lk>32768||(heads!=24&&heads!=40))return -1;
    if(tile==128)return launch<128,0>(q,k,v,out,lq,lk,heads,stream);
    if(tile==64)return launch<64,0>(q,k,v,out,lq,lk,heads,stream);
    if(tile==32)return launch<32,0>(q,k,v,out,lq,lk,heads,stream);
    if(tile==129)return launch<128,1>(q,k,v,out,lq,lk,heads,stream);
    if(tile==130)return launch<128,2>(q,k,v,out,lq,lk,heads,stream);
    if(tile==131)return launch<128,3>(q,k,v,out,lq,lk,heads,stream);
    return -2;
}
