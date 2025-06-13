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


__device__ uint get_smid(void) {

     uint ret;

     asm("mov.u32 %0, %smid;" : "=r"(ret) );

     return ret;

}

__global__ void fma_fp32_ilp4(float *a, float *b, float *c, long long num_itrs, int *sm)
{
    float op1 = a[threadIdx.x];
    float op2 = b[threadIdx.x];
    float op3 = 1.0f;
    float op4 = 1.0f;
    float op5 = 1.0f;
    float op6 = 1.0f;

    // if (threadIdx.x==0)
    //   sm[blockIdx.x]=get_smid();

    for (long long i = 0; i < num_itrs; i++)
    {
        op3 = __fmaf_rn(op1, op2, op3);
        op4 = __fmaf_rn(op1, op2, op4);
        op5 = __fmaf_rn(op1, op2, op5);
        op6 = __fmaf_rn(op1, op2, op6);
    }
    c[threadIdx.x] = op3 + op4 + op5 + op6;

}


__global__ void copy_kernel(float *in, float *out, long long num_floats, long long num_itr)
{
    // copies in to out, using memory coalescing
    size_t start = threadIdx.x + blockDim.x * blockIdx.x;
    size_t step = gridDim.x * blockDim.x;
    for (size_t j = 0; j < num_itr; j++)
    {
        for (size_t i = start; i < num_floats; i += step)
        {
            out[i] = in[i];
        }
    }
    //  for (long long i = 0; i < num_itr; ++i)
    // {
    //     asm volatile("nanosleep.u32 1000;");
    // }
}


extern "C"
{
    struct ComputeKernelData{
        float *d_a;
        float *d_b;
        float *d_c;
        cudaStream_t stream;
    };
}


extern "C" {
    struct CopyKernelData{
        float *d_in;
        float *d_out;
        cudaStream_t stream;
    };
}


extern "C" CopyKernelData* init_copy_memory(int num_elems)
{
    cudaStream_t stream;
    float *in, *d_in, *d_out;

    size_t size_bytes = num_elems * sizeof(float);

    in = (float *)malloc(size_bytes);

    for (int i = 0; i < num_elems; i++)
    {
        in[i] = 0.0f;
    }

    CUDACHECK(cudaMalloc(&d_in, size_bytes));
    CUDACHECK(cudaMalloc(&d_out, size_bytes));

    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUDACHECK(cudaMemcpyAsync(d_in, in, size_bytes, cudaMemcpyHostToDevice, stream));

    free(in);

    CopyKernelData* cpd = (CopyKernelData*)malloc(sizeof(CopyKernelData));
    cpd->d_in = d_in;
    cpd->d_out = d_out;
    cpd->stream = stream;

    return cpd;
}

extern "C" ComputeKernelData* init_compute_memory(int num_elems)
{
    cudaStream_t stream;
    float *a, *b, *d_a, *d_b, *d_c;

    printf("num_elems is %d\n", num_elems);
    size_t size_bytes = num_elems * sizeof(float);

    a = (float *)malloc(size_bytes);
    b = (float *)malloc(size_bytes);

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

    ComputeKernelData* ckd = (ComputeKernelData *)malloc(sizeof(ComputeKernelData));
    ckd->d_a = d_a;
    ckd->d_b = d_b;
    ckd->d_c = d_c;
    ckd->stream = stream;

    struct cudaDeviceProp devProp;
    cudaGetDeviceProperties(&devProp, 0);
    printf("cudaDevAttrMultiProcessorCount: %d\n\n", devProp.multiProcessorCount);

    return ckd;
}

extern "C" void run_compute_kernel(ComputeKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_itrs)
{
    int *sm, *sm_d;
    sm = (int *) malloc(num_tb*sizeof(*sm));
    cudaMalloc((void**)&sm_d,num_tb*sizeof(*sm_d));

    printf("BEFORE RUNNING\n");

    fma_fp32_ilp4<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_a, ckd->d_b, ckd->d_c, num_itrs, sm_d);
    CUDACHECK(cudaDeviceSynchronize()); // seperate process
    printf("AFTER RUNNING\n");

    // cudaMemcpy(sm, sm_d, num_tb*sizeof(int), cudaMemcpyDeviceToHost);

    // for (int i=0;i<num_tb;i++)
    //   printf("[INTERFERENCE] %d %d\n",i,sm[i]);

}

extern "C" void run_copy_kernel(CopyKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_floats, long long num_itrs)
{
    printf("BEFORE RUNNING\n");

    //CUDACHECK(cudaFuncSetAttribute(copy_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 75));
    copy_kernel<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_in, ckd->d_out, num_floats, num_itrs);
    CUDACHECK(cudaDeviceSynchronize()); // seperate process
    printf("AFTER RUNNING\n");
}

extern "C" void free_compute_memory(ComputeKernelData* ckd)
{
    if (ckd) {
        cudaFree(ckd->d_a);
        cudaFree(ckd->d_b);
        cudaFree(ckd->d_c);
        cudaStreamDestroy(ckd->stream);
        free(ckd);
    }
}

extern "C" void free_copy_memory(CopyKernelData* ckd)
{
    if (ckd) {
        cudaFree(ckd->d_in);
        cudaFree(ckd->d_out);
        cudaStreamDestroy(ckd->stream);
        free(ckd);
    }
}