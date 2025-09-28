#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cstring>  // for strcmp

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

#define CUDA_DRV(call)                                                  \
    do {                                                                \
        CUresult _status = (call);                                      \
        if ( CUDA_SUCCESS != _status) {                                 \
            printf("Failed: Cuda error %s:%d '%d'\n", __FILE__, __LINE__, _status); \
            exit(1);                                           \
        }                                                             \
    } while (0)

__device__ uint get_smid(void) {

     uint ret;

     asm("mov.u32 %0, %smid;" : "=r"(ret) );

     return ret;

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
    using vec_t = float4;
    size_t num_vecs = num_floats / 4;

    // treat pointers as float4*
    vec_t *in_vec = reinterpret_cast<vec_t*>(in);
    // //vec_t *out_vec = reinterpret_cast<vec_t*>(out);
    float res = 0;
    float outf=0;
    size_t tid = threadIdx.x + blockIdx.x * blockDim.x;

    size_t vec_start = threadIdx.x + blockDim.x * blockIdx.x;
    size_t vec_step = gridDim.x * blockDim.x;

    for (size_t j = 0; j < num_itr; j++)
    {
        for (size_t i = vec_start; i < num_vecs; i += vec_step)
        {
            float4 val = ((float4 *)in_vec)[i]; // vectorized copy, 4 floats at a time
            res += val.x;
            res += val.y;
            res += val.z;
            res += val.w;
        }
    }
    out[threadIdx.x] = res;
}


__global__ void l2_kernel(float *in, float *out, long long num_floats, long long num_itr)
{
    float val;

    for (long long i = 0; i < num_itr; i++)
    {
        for (size_t j = threadIdx.x; j < num_floats; j += blockDim.x)
        {
            val = in[j] * in[j];

            for (int offset = 16; offset > 0; offset /= 2)
            {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
        }

        if (threadIdx.x % 32 == 0)
        {
            out[blockIdx.x] += val;
        }
    }
}


__global__ void shared_mem_copy_kernel(float *in, float *out, int stride, long long num_itr)
{
    // we copy within shared memory, and use the stride to create bank-based conflicts
    // need to use dynamic shared memory, as compiler optimizes static shared memory away
    extern __shared__ float s_in[];
    
    int read_idx = ((threadIdx.x % 32) * stride) % 512; // create stride-based bank conflict
    int write_idx = (read_idx + 1) % 512; // write to a different bank

    s_in[read_idx] = in[read_idx];

    for (long long i = 0; i < num_itr; i++)
    {
        s_in[write_idx] = s_in[read_idx];
    }

    out[write_idx] = s_in[read_idx];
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

extern "C" {
    struct GlobalContextInfo{
        CUdevResource input;
        CUdevResource resources[2];
        CUdevResourceDesc desc[2];
        CUgreenCtx gctx[2];
        cudaStream_t streams[2];
        bool has_gcontext;
    };
}


void initialize_green_contexts(GlobalContextInfo* ginfo)
{

    cudaInitDevice(0, 0, 0); // TODO: possibly remove?
    // partitions GPU's SMs into 64 and 68 and assigns streams
    unsigned int nbGroups = 1; // number of groups to create
    unsigned int minCount = 64; // minimum SM count for green context for group 0
    printf("Obtaining SM resources from device...\n");
    cuDeviceGetDevResource((CUdevice)0, &(ginfo->input), CU_DEV_RESOURCE_TYPE_SM);
    printf("Total number of SMs: %u\n", ginfo->input.sm.smCount);

    CUDA_DRV(cuDevSmResourceSplitByCount(
            &(ginfo->resources[0]),   // first group
            &nbGroups,
            &(ginfo->input),
            &(ginfo->resources[1]),   // remainder
            0,
            minCount
    ));
    printf("Resources split.\n");
    for (int i=0; i<2; i++) {
        printf("%d: %d SMs\n", i, (ginfo->resources[i]).sm.smCount);
    }

    printf("Generating descriptors\n");
    CUDA_DRV(cuDevResourceGenerateDesc(&(ginfo->desc[0]), &(ginfo->resources[0]), 1)); // TODO: is 1 correct here?
    CUDA_DRV(cuDevResourceGenerateDesc(&(ginfo->desc[1]), &(ginfo->resources[1]), 1));

    printf("Creating green contexts...\n");
    CUDA_DRV(cuGreenCtxCreate(&(ginfo->gctx[0]), ginfo->desc[0], (CUdevice)0, CU_GREEN_CTX_DEFAULT_STREAM));
    printf("Green context A created.\n");

    CUDA_DRV(cuGreenCtxCreate(&(ginfo->gctx[1]), ginfo->desc[1], (CUdevice)0, CU_GREEN_CTX_DEFAULT_STREAM));
    printf("Green context B created.\n");

    CUcontext main_ctx;
    CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, ginfo->gctx[0]));
    CUDA_DRV(cuCtxSetCurrent(main_ctx));
    printf("Set 0 ok.\n");

    printf("Creating and associating streams to the green context\n");
    CUDA_DRV(cuGreenCtxStreamCreate(&(ginfo->streams[0]), ginfo->gctx[0], CU_STREAM_NON_BLOCKING, 0)); // TODO: check 0 here
    CUDA_DRV(cuGreenCtxStreamCreate(&(ginfo->streams[1]), ginfo->gctx[1], CU_STREAM_NON_BLOCKING, 0));
    printf("Streams successfully created and associated\n");


}

extern "C" void* get_stream(int idx, GlobalContextInfo* info)
{
    return info->streams[idx];
}

extern "C" void sync_stream(int idx, GlobalContextInfo* info)
{
    CUDACHECK(cudaStreamSynchronize(info->streams[idx]));
}

extern "C" GlobalContextInfo* init(bool use_gcontext)
{
    GlobalContextInfo* ginfo = (GlobalContextInfo*)malloc(sizeof(GlobalContextInfo));
    if (use_gcontext) {
        initialize_green_contexts(ginfo);
        ginfo->has_gcontext = true;
    }
    else {
        CUDACHECK(cudaStreamCreateWithFlags(&(ginfo->streams[0]), cudaStreamNonBlocking));
        CUDACHECK(cudaStreamCreateWithFlags(&(ginfo->streams[1]), cudaStreamNonBlocking));
        ginfo->has_gcontext = false;
    }
    return ginfo;
}

extern "C" SleepKernelData* init_sleep(GlobalContextInfo* info, int idx)
{
    cudaStream_t stream = info->streams[idx];
    if (info->has_gcontext) {
        CUcontext main_ctx;
        CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, info->gctx[idx]));
        CUDA_DRV(cuCtxSetCurrent(main_ctx));
        printf("Set %d main context ok.\n", idx);
    }

    SleepKernelData* skd = (SleepKernelData*)malloc(sizeof(SleepKernelData));
    skd->stream = stream;

    return skd;
}

extern "C" CopyKernelData* init_copy_memory(int num_elems, GlobalContextInfo* info, int idx)
{
    cudaStream_t stream = info->streams[idx];
    if (info->has_gcontext) {
        CUcontext main_ctx;
        CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, info->gctx[idx]));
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

extern "C" ComputeKernelData* init_compute_memory(int num_elems, GlobalContextInfo* info, int idx)
{
    float *a, *b, *d_a, *d_b, *d_c;
    if (info->has_gcontext) {
        CUcontext main_ctx;
        CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, info->gctx[idx]));
        CUDA_DRV(cuCtxSetCurrent(main_ctx));
        printf("Set %d main context ok.\n", idx);
    }
    cudaStream_t stream = info->streams[idx];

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

extern "C" void run_copy_kernel(CopyKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_floats, long long num_itrs, bool set_percentage)
{
    if (set_percentage)
        CUDACHECK(cudaFuncSetAttribute(interf_copy_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    interf_copy_kernel<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_in, ckd->d_out, num_floats, num_itrs);
    //printf("AFTER RUNNING\n");
}


extern "C" void run_l2_kernel(CopyKernelData* ckd, int num_tb, int num_threads_per_tb, long long num_floats, long long num_itrs)
{
    //CUDACHECK(cudaFuncSetAttribute(copy_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 75));
    l2_kernel<<<num_tb, num_threads_per_tb, 0, ckd->stream>>>(ckd->d_in, ckd->d_out, num_floats, num_itrs);
}

extern "C" void run_shared_mem_copy_kernel(CopyKernelData* ckd, int num_tb, int num_threads_per_tb, int dynamic_shared_mem, int stride, long long num_itrs)
{
    CUDACHECK(cudaFuncSetAttribute(shared_mem_copy_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    shared_mem_copy_kernel<<<num_tb, num_threads_per_tb, dynamic_shared_mem, ckd->stream>>>(ckd->d_in, ckd->d_out, stride, num_itrs);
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