#pragma once
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <ctime>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
#ifndef SPAN_STUBS
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif
namespace bounded170 {
constexpr size_t MiB=1048576ULL;
constexpr size_t quantum=256*MiB;
constexpr size_t keep=12288*MiB;
constexpr size_t margin=1024*MiB;
struct Allocation { CUdeviceptr base=0; size_t reserved=0,mapped=0; };
static Allocation live;
#ifndef SPAN_STUBS
static size_t available() {
    auto f=std::fopen("/proc/meminfo","r");
    if(!f)return 0;
    char buf[256]; unsigned long long n=0;
    while(std::fgets(buf,sizeof buf,f)) if(std::sscanf(buf,"MemAvailable: %llu kB",&n)==1)break;
    std::fclose(f);
    return n<256ULL*1024*1024 ? n*1024 : 0;
}
static bool fresh() {
    const char* name=std::getenv("DS41_TRIAL_LEASE");
    if(!name || name[0]!='/') return false;
    auto f=std::fopen(name,"r");
    if(!f)return false;
    long long t=0;int n=std::fscanf(f,"%lld",&t);
    std::fclose(f);
    struct timespec ts{};
    if(n!=1||t<=0||clock_gettime(CLOCK_MONOTONIC,&ts))return false;
    const long long age=ts.tv_sec*1000000000LL+ts.tv_nsec-t;
    return age>=0 && age<1800000000LL;
}
#endif
// The virtual span is contiguous, each physical mapping is independently unwound.
static bool clear(Allocation& a){
    while(a.mapped){
        size_t tail=a.mapped%quantum;if(!tail)tail=quantum;
        if(cuMemUnmap(a.base+a.mapped-tail,tail)!=CUDA_SUCCESS)return false;
        a.mapped-=tail;
    }
    if(a.reserved && cuMemAddressFree(a.base,a.reserved)!=CUDA_SUCCESS)return false;
    a=Allocation{};return true;
}
static void release(void* p) {
    if(!p||reinterpret_cast<CUdeviceptr>(p)!=live.base||cuCtxSynchronize()!=CUDA_SUCCESS||!clear(live)){
        std::fprintf(stderr,"[bounded] release error\n");std::abort();
    }
}
static void* take(size_t bytes,int rank) {
    if(live.reserved||bytes<64*1024*MiB||bytes>80*1024*MiB||rank<0||rank>=4||!fresh())return nullptr;
    CUdevice dev=0;
    if(cudaFree(nullptr)!=cudaSuccess||cuCtxGetDevice(&dev)!=CUDA_SUCCESS)return nullptr;
    CUmemAllocationProp prop{}; prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=dev;
    CUmemAccessDesc acc{};acc.location=prop.location;acc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t gran=0;
    if(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM)!=CUDA_SUCCESS||!gran||quantum%gran)return nullptr;
    const size_t size=((bytes+gran-1)/gran)*gran;
    const size_t initial=available();
    if(initial<size+keep+margin)return nullptr;
    Allocation a;
    if(cuMemAddressReserve(&a.base,size,0,0,0)!=CUDA_SUCCESS)return nullptr;
    a.reserved=size;
    auto fail=[&](const char* step)->void*{
        std::fprintf(stderr,"[bounded] rank=%d stopped=%s mapped_mib=%zu\n",rank,step,a.mapped/MiB);
        if(!clear(a))std::abort();
        return nullptr;
    };
    std::fprintf(stderr,"[bounded] rank=%d requested=%zu span=%zu gran=%zu initial_mib=%zu\n",rank,bytes,size,gran,initial/MiB);
    while(a.mapped<size){
        const size_t chunk=std::min(quantum,size-a.mapped);
        const size_t headroom=std::min(initial-a.mapped,available());
        if(!fresh()||headroom<keep+margin+chunk)return fail("margin");
        CUmemGenericAllocationHandle handle{};
        if(cuMemCreate(&handle,chunk,&prop,0)!=CUDA_SUCCESS)return fail("physical");
        const CUdeviceptr pos=a.base+a.mapped;
        auto result=cuMemMap(pos,chunk,0,handle,0);
        if(result==CUDA_SUCCESS)a.mapped+=chunk;
        if(cuMemRelease(handle)!=CUDA_SUCCESS){clear(a); std::abort();}
        if(result!=CUDA_SUCCESS)return fail("map");
        if(cuMemSetAccess(pos,chunk,&acc,1)!=CUDA_SUCCESS)return fail("access");
        if(available()<keep+margin||!fresh())return fail("recheck");
        if(a.mapped%(8192*MiB)==0)std::fprintf(stderr,"[bounded] rank=%d mapped_mib=%zu\n",rank,a.mapped/MiB);
        usleep(5000);
    }
    live=a;
    std::fprintf(stderr,"[bounded] rank=%d complete=%zu free_mib=%zu\n",rank,a.mapped,available()/MiB);
    return reinterpret_cast<void*>(a.base);
}
}
