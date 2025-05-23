#include <stdio.h>
#include <cuda_runtime.h>

using namespace std;

#define CUDACHECK(cmd)                                                                            \
    do                                                                                            \
    {                                                                                             \
        cudaError_t e = cmd;                                                                      \
        if (e != cudaSuccess)                                                                     \
        {                                                                                         \
            printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)


__global__ void fma_fp32_ilp4(float *a, float *b, float *c, long long num_itrs)
{
    float op1 = a[threadIdx.x];
    float op2 = b[threadIdx.x];
    float op3 = 1.0f;
    float op4 = 1.0f;
    float op5 = 1.0f;
    float op6 = 1.0f;
    for (long long i = 0; i < num_itrs; i++)
    {
        op3 = __fmaf_rn(op1, op2, op3);
        op4 = __fmaf_rn(op1, op2, op4);
        op5 = __fmaf_rn(op1, op2, op5);
        op6 = __fmaf_rn(op1, op2, op6);
    }
    c[threadIdx.x] = op3 + op4 + op5 + op6;
}

extern "C" {
    struct ComputeKernelData{
        float *d_a;
        float *d_b;
        float *d_c;
        float *c;
        cudaStream_t stream;
    };
}

extern "C" ComputeKernelData* init_compute_memory(int num_elems)
{
    cudaStream_t stream;
    float *a, *b, *c, *d_a, *d_b, *d_c;
    
    size_t size_bytes = num_elems * sizeof(float);
    
    a = (float *)malloc(size_bytes);
    b = (float *)malloc(size_bytes);
    c = (float *)malloc(size_bytes);
    
    for (int i = 0; i < num_elems; i++)
    {
        a[i] = 1.0f;
        b[i] = 1.0f;
    }

    CUDACHECK(cudaMalloc(&d_a, size_bytes));
    CUDACHECK(cudaMalloc(&d_b, size_bytes));
    CUDACHECK(cudaMalloc(&d_c, size_bytes));
    
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUDACHECK(cudaMemcpyAsync(d_a, a, size_bytes, cudaMemcpyHostToDevice, stream));
    CUDACHECK(cudaMemcpyAsync(d_b, b, size_bytes, cudaMemcpyHostToDevice, stream));

    free(a);
    free(b);

    ComputeKernelData* ip = (ComputeKernelData *)malloc(sizeof(ComputeKernelData));
    ip->d_a = d_a;
    ip->d_b = d_b;
    ip->d_c = d_c;
    ip->c = c;
    ip->stream = stream;

    return ip;
}

extern "C" void run_compute_kernel(ComputeKernelData* kd, int num_tb, int num_threads_per_tb, long long num_itrs)
{
    fma_fp32_ilp4<<<num_tb, num_threads_per_tb, 0, kd->stream>>>(kd->d_a, kd->d_b, kd->d_c, num_itrs);
}

extern "C" void free_compute_memory(ComputeKernelData* kd)
{
    printf("****** Cleaning up data ****** \n");
    if (kd) {
        cudaFree(kd->d_a);
        cudaFree(kd->d_b);
        cudaFree(kd->d_c);
        cudaStreamDestroy(kd->stream);
        free(kd->c);
        free(kd);
    }
    printf("****** Data cleaned up ****** \n");
}
