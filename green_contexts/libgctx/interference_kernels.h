#include <stdio.h>
#include <cuda.h>
#include <cstring>  // for strcmp

// extern "C" GctxContextsInfo* init(bool useGctx, unsigned int smCountA)
// {
//     GctxContextsInfo* gInfo = (GctxContextsInfo*) calloc(1, sizeof(GctxContextsInfo));
//     if (useGctx) {
//         initializeGreenContexts(gInfo, smCountA);
//     }
//     else {
//         CUDACHECK(cudaStreamCreateWithFlags(&(gInfo->streams[0]), cudaStreamNonBlocking));
//         CUDACHECK(cudaStreamCreateWithFlags(&(gInfo->streams[1]), cudaStreamNonBlocking));
//     }

//     return gInfo;
// }

extern "C"
{
    struct SleepKernelData{
        cudaStream_t stream;
    };

    struct ComputeKernelData{
        float *d_a;
        float *d_b;
        float *d_c;
        cudaStream_t stream;
    };

    struct CopyKernelData{
        float *d_in;
        float *d_out;
        cudaStream_t stream;
    };
}

extern "C" SleepKernelData* init_sleep();
extern "C" CopyKernelData* init_copy_memory(int num_elems, cudaStream_t stream);
extern "C" ComputeKernelData* init_compute_memory(int num_elems, cudaStream_t stream);

extern "C" void run_sleep_kernel(SleepKernelData* skd, int num_tb, int num_threads_per_tb, long long num_itrs);
extern "C" void run_compute_kernel(const char* kernel_name, ComputeKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_itrs);
extern "C" void run_copy_kernel(CopyKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_floats, long long num_itrs);

extern "C" void free_sleep(SleepKernelData* skd);
extern "C" void free_compute_memory(ComputeKernelData* ckd);
extern "C" void free_copy_memory(CopyKernelData* ckd);
