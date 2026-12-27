// SPDX-License-Identifier: Apache-2.0
// TensorFold Hy4 EXL3 FP16 decode. One warp produces 16 channels x up to 8 tokens.
#include <cuda_fp16.h>
template<bool Q> __device__ __forceinline__ void project(const unsigned* x,const uint4* w,half* y,int R){
 constexpr int K=Q?192:512,N=Q?512:256;
 int H=Q?gridDim.z:gridDim.y,h=Q?blockIdx.z:blockIdx.y;
 int lane=threadIdx.x%32,tile=blockIdx.x%(N/64)*4+threadIdx.x/32;
 int base=(Q?blockIdx.y:blockIdx.x/(N/64))*8;
 int row=base+lane/4; if(row>=R)row=base;
 x+=(Q?(row*H+h)*128:(h*R+row)*256)+(lane%4);
 w+=(h*(N/16)+tile)*(K/16)*32+lane;
 float a=0,b=0,c=0,d=0;
 #pragma unroll
 for(int i=0;i<K/16;i++){
  const unsigned* p=(const unsigned*)(w+i*32-lane);
  uint2 ab=((const uint2*)p)[lane];unsigned z=p[64+lane];
  unsigned code[4]={ab.x,ab.y,z,((ab.x>>12)&0x000f000f)|((ab.y>>8)&0x00f000f0)|((z>>4)&0x0f000f00)};
  unsigned mask=0;
  #pragma unroll
  for(int j=0;j<4;j++)mask|=code[j] & (code[j]<<1) & (code[j]<<2) & (code[j]<<3);
  unsigned aux=0;
  if(mask & 0x04000400)aux=p[96+lane];
  unsigned v[4];
  #pragma unroll
  for(int j=0;j<4;j++){
   unsigned l=(aux>>(6*j))&7, r=(aux>>(6*j+3))&7;
   unsigned m=(l?0x0780:0)|(r?0x07800000:0);
   v[j]=(((code[j]^m)&0x07ff07ff)<<3)|((code[j]&0x08000800)<<4)|l|(r<<16);
  }
  uint4 t=make_uint4(v[0],v[1],v[2],v[3]);
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(a),"+f"(b),"+f"(c),"+f"(d):"r"(t.x),"r"(t.y),"r"(t.z),"r"(t.w),"r"(x[i*8]),"r"(x[i*8+4]));
 }
 int r=base+(lane%4)*2;
 y+=tile*16+lane/4;
 if(r<R){int j=(Q?h*R+r:r*H+h)*N;y[j]=__float2half(a);y[j+8]=__float2half(c);}
 if(r+1<R){int j=(Q?h*R+r+1:(r+1)*H+h)*N;y[j]=__float2half(b);y[j+8]=__float2half(d);}
}
extern "C" __global__ void tf_hy41_q(const unsigned*x,const uint4*w,half*y,int R){project<true>(x,w,y,R);}
extern "C" __global__ void tf_hy41_v(const unsigned*x,const uint4*w,half*y,int R){project<false>(x,w,y,R);}
#ifdef HOST_TEST
extern "C" int launch(int q,int H,int R,const unsigned*x,const uint4*w,half*y,cudaStream_t s){
 if(q)tf_hy41_q<<<dim3(8,(R+7)/8,H),128,0,s>>>(x,w,y,R);
 else tf_hy41_v<<<dim3(4*((R+7)/8),H),128,0,s>>>(x,w,y,R);
 return cudaGetLastError();}
#endif