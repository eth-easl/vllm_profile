#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstring>  // for strcmp

#define CUDACHECK(cmd) \
    do \
    { \
        cudaError_t e = cmd; \
        if (e != cudaSuccess) \
        { \
            printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
            exit(1); \
        } \
    } while (0)

#define CUDA_DRV(call) \
    do { \
        CUresult _status = (call); \
        if ( CUDA_SUCCESS != _status) { \
            printf("Failed: Cuda error %s:%d '%d'\n", __FILE__, __LINE__, _status); \
            exit(1); \
        } \
    } while (0)

__device__ uint get_smid(void) {

    uint ret;
    asm("mov.u32 %0, %smid;" : "=r"(ret) );
    return ret;
}

extern "C" {
    struct GctxContextsInfo{
        CUdevResource input;
        CUdevResource resources[2];
        CUdevResourceDesc desc[2];
        CUgreenCtx gctx[2];
        cudaStream_t streams[2];
        bool hasGctx;
    };
}

void initializeGreenContexts(GctxContextsInfo* gInfo, unsigned int smCountA)
{
    
    cudaInitDevice(0, 0, 0); // TODO: possibly remove?

    
    printf("Obtaining SM resources from device...\n");
    cuDeviceGetDevResource((CUdevice)0, &(gInfo->input), CU_DEV_RESOURCE_TYPE_SM);
    printf("Total number of SMs: %u\n", gInfo->input.sm.smCount);
    
    unsigned int nbGroups = 1; // number of groups to create
    CUDA_DRV(cuDevSmResourceSplitByCount(
            &(gInfo->resources[0]),   // first group
            &nbGroups,
            &(gInfo->input),
            &(gInfo->resources[1]),   // remainder
            0,
            smCountA
    ));

    printf("Resources split.\n");
    for (int i=0; i<2; i++) {
        printf("%d: %d SMs\n", i, (gInfo->resources[i]).sm.smCount);
    }

    printf("Generating descriptors\n");
    CUDA_DRV(cuDevResourceGenerateDesc(&(gInfo->desc[0]), &(gInfo->resources[0]), 1)); // TODO: is 1 correct here?
    CUDA_DRV(cuDevResourceGenerateDesc(&(gInfo->desc[1]), &(gInfo->resources[1]), 1));

    printf("Creating green contexts...\n");
    CUDA_DRV(cuGreenCtxCreate(&(gInfo->gctx[0]), gInfo->desc[0], (CUdevice) 0, CU_GREEN_CTX_DEFAULT_STREAM));
    printf("Green context A created.\n");

    CUDA_DRV(cuGreenCtxCreate(&(gInfo->gctx[1]), gInfo->desc[1], (CUdevice) 0, CU_GREEN_CTX_DEFAULT_STREAM));
    printf("Green context B created.\n");

    // FIXME: why is this only for gctx[0]?
    CUcontext main_ctx;
    CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, gInfo->gctx[0]));
    CUDA_DRV(cuCtxSetCurrent(main_ctx));
    printf("Set 0 ok.\n");

    printf("Creating and associating streams to the green context\n");
    CUDA_DRV(cuGreenCtxStreamCreate(&(gInfo->streams[0]), gInfo->gctx[0], CU_STREAM_NON_BLOCKING, 0)); // TODO: check 0 here
    CUDA_DRV(cuGreenCtxStreamCreate(&(gInfo->streams[1]), gInfo->gctx[1], CU_STREAM_NON_BLOCKING, 0));
    printf("Streams successfully created and associated\n");

    gInfo->hasGctx = true;
}

extern "C" void* getStream(int idx, GctxContextsInfo* gInfo)
{
    return gInfo->streams[idx];
}

extern "C" void syncStream(int idx, GctxContextsInfo* gInfo)
{
    CUDACHECK(cudaStreamSynchronize(gInfo->streams[idx]));
}

extern "C" GctxContextsInfo* init(bool useGctx, unsigned int smCountA)
{
    GctxContextsInfo* gInfo = (GctxContextsInfo*) calloc(1, sizeof(GctxContextsInfo));
    if (useGctx) {
        initializeGreenContexts(gInfo, smCountA);
    }
    else {
        CUDACHECK(cudaStreamCreateWithFlags(&(gInfo->streams[0]), cudaStreamNonBlocking));
        CUDACHECK(cudaStreamCreateWithFlags(&(gInfo->streams[1]), cudaStreamNonBlocking));
    }

    return gInfo;
}

__global__ void sleep_kernel(long long num_itr)
{
    for (long long i = 0; i < num_itr; ++i)
    {
        asm volatile("nanosleep.u32 1000000;");
    }
}


__global__ void fma_fp32_ilp1(float *a, float *b, float *c, long long num_itrs)
{
    float op1 = a[threadIdx.x];
    float op2 = b[threadIdx.x];
    float op3 = 1.0f;
    for (long long i = 0; i < num_itrs; i++)
    {
        op3 = __fmaf_rn(op1, op2, op3);
    }
    c[threadIdx.x] = op3;
}


__global__ void fma_fp32_ilp2(float *a, float *b, float *c, long long num_itrs)
{
    float op1 = a[threadIdx.x];
    float op2 = b[threadIdx.x];
    float op3 = 1.0f;
    float op4 = 1.0f;
    for (long long i = 0; i < num_itrs; i++)
    {
        op3 = __fmaf_rn(op1, op2, op3);
        op4 = __fmaf_rn(op1, op2, op4);
    }
    c[threadIdx.x] = op3 + op4;
}


__global__ void fma_fp32_ilp3(float *a, float *b, float *c, long long num_itrs)
{
    float op1 = a[threadIdx.x];
    float op2 = b[threadIdx.x];
    float op3 = 1.0f;
    float op4 = 1.0f;
    float op5 = 1.0f;
    for (long long i = 0; i < num_itrs; i++)
    {
        op3 = __fmaf_rn(op1, op2, op3);
        op4 = __fmaf_rn(op1, op2, op4);
        op5 = __fmaf_rn(op1, op2, op5);
    }
    c[threadIdx.x] = op3 + op4 + op5;
}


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

    //  for (long long i = 0; i < num_itrs; ++i)
    // {
    //     asm volatile("nanosleep.u32 1000;");
    // }

}


__global__ void mul_fp32_ilp4(float *a, float *b, float *c, long long num_itr)
{
    float op1 = a[threadIdx.x];
    float op2 = b[threadIdx.x];
    float op3 = 1.0f;
    float op4 = 1.0f;
    float op5 = 1.0f;
    float op6 = 1.0f;
    for (long long i = 0; i < num_itr; i++)
    {
        op3 = __fmul_rn(op1, op3);
        op4 = __fmul_rn(op2, op4);
        op5 = __fmul_rn(op1, op5);
        op6 = __fmul_rn(op2, op6);
    }
    c[threadIdx.x] = op3 + op4 + op5 + op6;
}


__global__ void interf_copy_kernel(float *in, float *out, long long num_floats, long long num_itr)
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
    struct SleepKernelData{
        cudaStream_t stream;
    };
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

extern "C" SleepKernelData* init_sleep()
{
    cudaStream_t stream;
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    SleepKernelData* skd = (SleepKernelData*)malloc(sizeof(SleepKernelData));
    skd->stream = stream;

    return skd;
}


extern "C" CopyKernelData* init_copy_memory(int num_elems, GctxContextsInfo* gInfo, int idx)
{
    cudaStream_t stream = gInfo->streams[idx];
    if (gInfo->hasGctx) {
        CUcontext main_ctx;
        CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, gInfo->gctx[idx]));
        CUDA_DRV(cuCtxSetCurrent(main_ctx));
        printf("Set %d main context ok.\n", idx);
    }
    float *in, *d_in, *d_out;

    size_t size_bytes = num_elems * sizeof(float);

    in = (float *)malloc(size_bytes);

    for (int i = 0; i < num_elems; i++)
    {
        in[i] = 0.0f;
    }

    CUDACHECK(cudaMalloc(&d_in, size_bytes));
    CUDACHECK(cudaMalloc(&d_out, size_bytes));

    CUDACHECK(cudaMemcpyAsync(d_in, in, size_bytes, cudaMemcpyHostToDevice, stream));

    free(in);

    CopyKernelData* cpd = (CopyKernelData*)malloc(sizeof(CopyKernelData));
    cpd->d_in = d_in;
    cpd->d_out = d_out;
    cpd->stream = stream;

    return cpd;
}

extern "C" ComputeKernelData* init_compute_memory(int num_elems, GctxContextsInfo* gInfo, int idx)
{
    float *a, *b, *d_a, *d_b, *d_c;
    if (gInfo->hasGctx) {
        CUcontext main_ctx;
        CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, gInfo->gctx[idx]));
        CUDA_DRV(cuCtxSetCurrent(main_ctx));
        printf("Set %d main context ok.\n", idx);
    }
    cudaStream_t stream = gInfo->streams[idx];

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


extern "C" void run_sleep_kernel(SleepKernelData* skd, int num_tb, int num_threads_per_tb, long long num_itrs)
{
    int shared_mem_config = 75;
    CUDACHECK(cudaFuncSetAttribute(sleep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, shared_mem_config));
    sleep_kernel<<<num_tb, num_threads_per_tb, 0, skd->stream>>>(num_itrs);
}


extern "C" void run_compute_kernel(const char* kernel_name, ComputeKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_itrs)
{
    int shared_mem_config = 75;
    if (strcmp(kernel_name, "fma_fp32_ilp1") == 0)
    {
        CUDACHECK(cudaFuncSetAttribute(fma_fp32_ilp1, cudaFuncAttributePreferredSharedMemoryCarveout, shared_mem_config));
        fma_fp32_ilp1<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_a, ckd->d_b, ckd->d_c, num_itrs);
    }
    else if (strcmp(kernel_name, "fma_fp32_ilp2") == 0)
    {
        CUDACHECK(cudaFuncSetAttribute(fma_fp32_ilp2, cudaFuncAttributePreferredSharedMemoryCarveout, shared_mem_config));
        fma_fp32_ilp2<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_a, ckd->d_b, ckd->d_c, num_itrs);
    }
    else if (strcmp(kernel_name, "fma_fp32_ilp3") == 0)
    {
        CUDACHECK(cudaFuncSetAttribute(fma_fp32_ilp3, cudaFuncAttributePreferredSharedMemoryCarveout, shared_mem_config));
        fma_fp32_ilp3<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_a, ckd->d_b, ckd->d_c, num_itrs);
    }
    else if (strcmp(kernel_name, "fma_fp32_ilp4") == 0)
    {
        CUDACHECK(cudaFuncSetAttribute(fma_fp32_ilp4, cudaFuncAttributePreferredSharedMemoryCarveout, shared_mem_config));
        fma_fp32_ilp4<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_a, ckd->d_b, ckd->d_c, num_itrs);
    }
    else if (strcmp(kernel_name, "mul_fp32_ilp4") == 0)
    {
        CUDACHECK(cudaFuncSetAttribute(mul_fp32_ilp4, cudaFuncAttributePreferredSharedMemoryCarveout, shared_mem_config));
        mul_fp32_ilp4<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_a, ckd->d_b, ckd->d_c, num_itrs);
    } else {
        printf("Unknown kernel %s\n", kernel_name);
    }
}

extern "C" void run_copy_kernel(CopyKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_floats, long long num_itrs)
{
    printf("BEFORE RUNNING\n");

    //CUDACHECK(cudaFuncSetAttribute(copy_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 75));
    interf_copy_kernel<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_in, ckd->d_out, num_floats, num_itrs);
    CUDACHECK(cudaDeviceSynchronize()); // seperate process
    //printf("AFTER RUNNING\n");
}


extern "C" void free_sleep(SleepKernelData* skd)
{
    if (skd)
    {
        cudaStreamDestroy(skd->stream);
        free(skd);
    }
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