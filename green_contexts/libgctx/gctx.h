#include <cuda.h>

#include "helpers.h"

extern "C" {
    struct GctxSplit {
        bool hasGctx;
        CUdevResource input;
        CUdevResource resources[2];
        CUdevResourceDesc descriptors[2];
        CUgreenCtx gctx[2];
        cudaStream_t streams[2];
    };
}

extern "C" GctxSplit* newGctxSplit(bool useGctx, unsigned int smCountA, bool initDevice);
extern "C" void initGctxSplit(GctxSplit* gctxSplit, bool useGctx, unsigned int smCountA, bool initDevice);

extern "C" void setCurrentCtx(GctxSplit* gctxSplit, unsigned int idx);
extern "C" cudaStream_t getStream(GctxSplit* gctxSplit, unsigned int idx);
extern "C" void syncStream(GctxSplit* gctxSplit, unsigned int idx);
