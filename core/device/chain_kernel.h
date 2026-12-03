/* chain_kernel.h -- the chained form's wait and completion for the core's own kernels
 * (RadKernelChainFn, abi/rad_abi.h).
 *
 * The backend gives a kernel named r4dchain* a record at RAD_CHAIN_KARG_OFF and drops its barrier
 * bit behind another chained kernel. Before the first read one lane waits for the queue's counter
 * to reach the record's target; after the last write the block releases and adds 1. A record that
 * does not check out means: run plain. Every block must reach rad_chain_done exactly once.
 */
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#include "rad_abi.h"

struct RadChainRec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

/* The record's own check: magic ^ target ^ ctr ^ RAD_CHAIN_CHECK (abi/rad_abi.h). One copy of the
 * arithmetic for both forms below, so the two cannot drift. */
__device__ __forceinline__ bool rad_chain_ok(unsigned long long magic, unsigned long long target,
                                             unsigned long long ctr, unsigned long long check) {
    return magic == RAD_CHAIN_MAGIC && check == (magic ^ target ^ ctr ^ RAD_CHAIN_CHECK);
}

__device__ __forceinline__ const RadChainRec* rad_chain_rec() {
    const RadChainRec* r = (const RadChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                RAD_CHAIN_KARG_OFF);
    return rad_chain_ok(r->magic, r->target, (unsigned long long)(uintptr_t)r->ctr, r->check)
               ? r : nullptr;
}

/* The same validation with the record left in the caller's registers instead of a pointer into the
 * argument segment. The host writes the slot once per dispatch (aql.cpp: chain_record) and does not
 * touch it again until the ring laps, so every field keeps the value it had at the read: a kernel
 * that waits and then completes reads the segment four times here where rad_chain_rec() +
 * rad_chain_wait() + rad_chain_done() read it twelve, and on a card whose kernel arguments sit in
 * pinned host memory (a PCI BAR smaller than its VRAM) each of those reads crosses the link.
 * True means the slot carries a record to honour; false means run plain, and `out` is untouched. */
__device__ __forceinline__ bool rad_chain_load(RadChainRec* out) {
    const RadChainRec* r = (const RadChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                RAD_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    const unsigned long long ctr = (unsigned long long)(uintptr_t)r->ctr;
    if (!rad_chain_ok(magic, target, ctr, check)) return false;
    out->magic = magic;
    out->target = target;
    out->ctr   = r->ctr;
    out->check = check;
    return true;
}

/* The wait and the completion for a record already in registers (rad_chain_load): the same lane
 * test, the same spin on `ctr` against `target`, the same barrier, acquire and cache emptying. */
__device__ __forceinline__ void rad_chain_wait(const RadChainRec& r) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        while (__hip_atomic_load(r.ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < r.target)
            __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    /* The fence empties the vector caches. A load every lane shares may be a scalar one, and the
     * scalar data cache still holds what a launch read from the address before the launch in front
     * of this one wrote it: only the packet processor's acquire empties that cache, and it runs
     * when the kernel is launched, before the launch in front has written. */
    asm volatile("s_dcache_inv" ::: "memory");
}

/* The completion for a record already in registers: the same release, the same barrier, the same
 * single add by one lane a block. */
__device__ __forceinline__ void rad_chain_done(const RadChainRec& r) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        __hip_atomic_fetch_add(r.ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void rad_chain_wait() {
    RadChainRec r{};
    if (!rad_chain_load(&r)) return;
    rad_chain_wait(r);
}

__device__ __forceinline__ void rad_chain_done() {
    RadChainRec r{};
    if (!rad_chain_load(&r)) return;
    rad_chain_done(r);
}
