/* mflashkv_nvme.hip -- GPU-initiated local NVMe slab kernel compiled into rad_core.
 *
 * Compiled for all RAD_CORE_GPU_TARGETS (uncompressed fat binary) and launched onto
 * TierExec::stream_ through aql.cpp's intercepted hipLaunchKernel, creating zero extra
 * hardware queues. */
#include <hip/hip_runtime.h>

#include "local.hpp"

namespace {

__global__ __launch_bounds__(mflashkv::hip::detail::kFinishThreads)
void rad_mflashkv_run_slab(const mflashkv::SlabBatch* batch, mflashkv::Operation op, bool fua) {
    if (!batch || !batch->link || !batch->count)
        return;
    mflashkv::hip::detail::run_local_slab(*batch, op, fua);
}

}  // namespace

extern "C" int rad_mflashkv_launch_slab(const void* d_batch, int is_write, int fua, void* stream) {
    if (!d_batch) return -1;
    const auto op = is_write ? mflashkv::Operation::Write : mflashkv::Operation::Read;
    hipLaunchKernelGGL(rad_mflashkv_run_slab, dim3(1),
                       dim3(mflashkv::hip::detail::kFinishThreads), 0, (hipStream_t)stream,
                       static_cast<const mflashkv::SlabBatch*>(d_batch), op, fua != 0);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
