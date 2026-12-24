#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(_WIN32)
#define SM75_EXPORT __declspec(dllexport)
#else
#define SM75_EXPORT __attribute__((visibility("default")))
#endif
struct alignas(8) Vec {half x[4];};
template<int FORM>
__device__ __forceinline__ float dot(float x,float a,float y,float b){
    if constexpr(FORM==0) return __fadd_rn(__fmul_rn(x,a),__fmul_rn(y,b));
    if constexpr(FORM==1) return __fmaf_rn(x,a,__fmul_rn(y,b));
    return __fmaf_rn(y,b,__fmul_rn(x,a));
}
// One warp per 128-dimensional head. Same four elements per lane and reduction
// order as the vectorized PyTorch RMSNorm, with explicit rounding before RoPE.
template<int FORM>
__global__ void norm_rope(const Vec* __restrict__ input,const float* __restrict__ scale,
    const float4* __restrict__ freq,Vec* __restrict__ output,int L,int H,float eps) {
    const int head=blockIdx.y, pos=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    if(pos>=L)return;
    const Vec u=input[(pos*H+head)*32+lane];
    float sum=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        float a=__half2float(u.x[j]);
        sum=__fmaf_rn(a,a,sum);
    }
    #pragma unroll
    for(int d=16;d>0;d>>=1) sum=__fadd_rn(sum,__shfl_down_sync(0xffffffff,sum,d));
    const float r=rsqrtf(__fadd_rn(__shfl_sync(0xffffffff,sum,0)*0.0078125f,eps));
    float a[4];
    #pragma unroll
    for(int j=0;j<4;j++)
        a[j]=__half2float(__float2half_rn(__fmul_rn(__fmul_rn(__half2float(u.x[j]),r),scale[lane*4+j])));
    Vec y;
    #pragma unroll
    for(int j=0;j<2;j++) {
        const float4 f=freq[pos*64+lane*2+j];
        y.x[2*j]=__float2half_rn(dot<FORM>(a[2*j],f.x,a[2*j+1],f.y));
        y.x[2*j+1]=__float2half_rn(dot<FORM>(a[2*j],f.z,a[2*j+1],f.w));
    }
    output[(head*L+pos)*32+lane]=y;
}
extern "C" SM75_EXPORT int project(const Vec* x,const float* scale,const float4* freq,Vec* out,int L,int H,float eps,int form,cudaStream_t stream) {
    dim3 grid((L+3)/4,H),block(32,4);
    if(form==0)norm_rope<0><<<grid,block,0,stream>>>(x,scale,freq,out,L,H,eps);
    else if(form==1)norm_rope<1><<<grid,block,0,stream>>>(x,scale,freq,out,L,H,eps);
    else norm_rope<2><<<grid,block,0,stream>>>(x,scale,freq,out,L,H,eps);
    return int(cudaGetLastError());
}
__global__ void gate_mul(const Vec* __restrict__ gate,Vec* attn,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const Vec g=gate[i]; Vec y=attn[i];
    #pragma unroll
    for(int j=0;j<4;j++){
        half w=__float2half_rn(1.f/(1.f+expf(-__half2float(g.x[j]))));
        y.x[j]=__hmul(w,y.x[j]);
    }
    attn[i]=y;
}
extern "C" SM75_EXPORT int gated(const Vec* gate,Vec* out,int count,cudaStream_t stream) {
    gate_mul<<<(count+255)/256,256,0,stream>>>(gate,out,count);
    return int(cudaGetLastError());
}
