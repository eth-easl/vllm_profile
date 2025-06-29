#include <cuda.h>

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
