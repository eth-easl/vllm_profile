#include <sys/wait.h>

#include "gctx.h"
#include "interference_kernels.h"
#include "cuda.h"
#include "unistd.h"

void splitRunWait(unsigned int smCount, size_t idx) {

    unsetenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");

    GctxSplit gctxSplit;
    initGctxSplit(&gctxSplit, true, smCount, true);

    ComputeKernelData* ckd = init_compute_memory(1024, getStream(&gctxSplit, idx));
    run_compute_kernel("mul_fp32_ilp4", ckd, 132, 1024, 6000000);

    syncStream(&gctxSplit, idx);
    printf("IDX %lu done\n", idx);
}

int main() {

    pid_t childPid = fork();

    if (childPid == 0) {
        splitRunWait(64, 1);
    } else {
        splitRunWait(64, 0);
        waitpid(childPid, NULL, 0);
    }

    return 0;
}
