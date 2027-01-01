#define SPAN_STUBS
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <unistd.h>
using CUdeviceptr=uintptr_t;
using CUmemGenericAllocationHandle=int;
using CUdevice=int;
struct Loc{int type,id;};
struct CUmemAllocationProp{int type;Loc location;};
struct CUmemAccessDesc{Loc location;int flags;};
enum {CUDA_SUCCESS=0,cudaSuccess=0,CU_MEM_ALLOCATION_TYPE_PINNED=1,CU_MEM_LOCATION_TYPE_DEVICE,CU_MEM_ACCESS_FLAGS_PROT_READWRITE,CU_MEM_ALLOC_GRANULARITY_MINIMUM};
int idx=0,mode=0,handles=0,max_live=0;
size_t mapped=0,span=0;
constexpr size_t M=1<<20;
int cudaFree(void*){return 0;}int cuCtxGetDevice(int*){return 0;}
int cuCtxSynchronize(){return 0;}
int cuMemGetAllocationGranularity(size_t* n,CUmemAllocationProp*,int){*n=(mode==7?3:2)*M;return 0;}
int cuMemAddressReserve(CUdeviceptr* p,size_t n,int,int,int){assert(!span);span=n;*p=65536;return 0;}
int cuMemAddressFree(CUdeviceptr p,size_t n){assert(!mapped&&p==65536&&n==span);span=0;return 0;}
int cuMemCreate(int* h,size_t n,CUmemAllocationProp*,int){if(++idx==24&&mode==2)return 1;assert(n<=256*M&&n>0);*h=idx;++handles;if(handles>max_live)max_live=handles;return 0;}
int cuMemMap(CUdeviceptr p,size_t n,int,int h,int){assert(p==65536+mapped&&h==idx&&mapped+n<=span);if(mode==3&&idx==20)return 1;mapped+=n;return 0;}
int cuMemRelease(int){handles--;return 0;}
int cuMemSetAccess(CUdeviceptr,size_t,CUmemAccessDesc*,int){return mode==4&&idx==19;}
int cuMemUnmap(CUdeviceptr p,size_t n){assert(p+n==65536+mapped&&n<=mapped);mapped-=n;return 0;}
namespace bounded170 {
size_t available(){return ((mode==1?84000:mode==5&&idx>=11?13000:105000)*M)-(mode==8?0:mapped);}
bool fresh(){return !(mode==6&&idx>=13);}
}
#define usleep(x) ((void)0)
#include "bounded.hpp"
int main(){
 for(mode=0;mode<=8;mode++){
  idx=0;
  auto p=bounded170::take(79924690944ULL-22347776,0);
  if(mode==0||mode==8){assert(p&&idx==298&&mapped==span);assert(!bounded170::take(75ULL*1024*M,1)); bounded170::release(p);}
  else assert(!p);
  assert(!handles&&!mapped&&!span);
 }
 assert(max_live==1);std::puts("PASS 9 allocation cases");
}
