#include "gctx.h"

#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <assert.h>
#include <string.h>

#include "helpers.h"

extern "C" GctxSplit* newGctxSplit(bool useGctx, unsigned int smCountA, bool initDevice) {
    GctxSplit* gctxSplit = (GctxSplit *) calloc(1, sizeof(GctxSplit));
    assert(gctxSplit);

    initGctxSplit(gctxSplit, useGctx, smCountA, initDevice);

    return gctxSplit;
}

extern "C" void initGctxSplit(GctxSplit* gctxSplit, bool useGctx, unsigned int smCountA, bool initDevice) {

    
    if (initDevice) {
        cudaInitDevice(0, 0, 0);
        printf("Initialized CUDA device\n");
    }
    
    CUDA_DRV(cuDeviceGetDevResource((CUdevice) 0, &(gctxSplit->input), CU_DEV_RESOURCE_TYPE_SM));
    printf("Total number of SMs: %u\n", gctxSplit->input.sm.smCount);
    
    if (useGctx) {
        unsigned int nbGroups = 1;
        CUDA_DRV(cuDevSmResourceSplitByCount(
            /* result (first group) = */ gctxSplit->resources,
            /* nbGroups = */ &nbGroups,
            /* input = */ &(gctxSplit->input),
            /* remaining (second group) = */ gctxSplit->resources + 1,
            /* useFlags = */ 0,
            /* minCount = */ smCountA
        ));
        
        unsigned int assignedSM = 0;
        
        for (size_t i = 0; i < 2; i++) {
            CUDA_DRV(cuDevResourceGenerateDesc(gctxSplit->descriptors + i, gctxSplit->resources + i, 1));
            CUDA_DRV(cuGreenCtxCreate(gctxSplit->gctx + i, gctxSplit->descriptors[i], (CUdevice) 0, CU_GREEN_CTX_DEFAULT_STREAM));
            CUDA_DRV(cuGreenCtxStreamCreate(gctxSplit->streams + i, gctxSplit->gctx[i], CU_STREAM_NON_BLOCKING, 0));
            assignedSM += gctxSplit->resources[i].sm.smCount;
            printf("Initialized split part %lu with %u SMs\n", i, gctxSplit->resources[i].sm.smCount);
        }
        
        assert(assignedSM == gctxSplit->input.sm.smCount && "All SMs are successfully split between groups.");
        gctxSplit->hasGctx = true;

    } else {
        memset(gctxSplit, 0, sizeof(GctxSplit));
        for (size_t i = 0; i < 2; i++) {
            CUDACHECK(cudaStreamCreateWithFlags(gctxSplit->streams + i, cudaStreamNonBlocking));
        }
    }

    return;
}

extern "C" void setCurrentCtx(GctxSplit* gctxSplit, unsigned int idx) {
    CUcontext main_ctx;
    CUDA_DRV(cuCtxFromGreenCtx(&main_ctx, gctxSplit->gctx[idx]));
    CUDA_DRV(cuCtxSetCurrent(main_ctx));
}

extern "C" cudaStream_t getStream(GctxSplit* gctxSplit, unsigned int idx)
{
    return gctxSplit->streams[idx];
}

extern "C" void syncStream(GctxSplit* gctxSplit, unsigned int idx)
{
    CUDACHECK(cudaStreamSynchronize(gctxSplit->streams[idx]));
}
