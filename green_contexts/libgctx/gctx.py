import ctypes
import os


PATH_PYTHON = os.path.abspath(__file__)
PATH_BASE = os.path.dirname(PATH_PYTHON)
PATH_LIB = os.path.join(
    PATH_BASE, 
    "build", 
    "libgctx_interference.so"
)

class GctxSplitStruct(ctypes.Structure):
    _fields_ = [
        ("input", ctypes.c_void_p),
        ("resources", ctypes.c_void_p),
        ("descriptors", ctypes.c_void_p),
        ("gctx", ctypes.c_void_p),
        ("streams", ctypes.c_void_p),
    ]

class GctxSplit:

    def __init__(
            self, use_gctx: bool, sm_count_a: int, init_device: bool, 
            assert_mps: bool = False, lib_gctx_kernels: str = PATH_LIB
        ):
        
        if assert_mps:
            assert(os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", 100) == 100)
            # For now make sure that mps does not interfer with partitioning
        
        self.lib = ctypes.CDLL(lib_gctx_kernels)

        self.lib.newGctxSplit.argtypes = [
            ctypes.c_bool,
            ctypes.c_uint,
            ctypes.c_bool,
        ]
        self.lib.newGctxSplit.restype = ctypes.POINTER(GctxSplitStruct)

        self.gctx_split = self.lib.newGctxSplit(use_gctx, sm_count_a, init_device)

    def set_current_ctx(self, idx: int):
        self.lib.setCurrentCtx.argtypes = [
            ctypes.POINTER(GctxSplitStruct),
            ctypes.c_uint,
        ]
        self.lib.setCurrentCtx.restype = None
        self.lib.setCurrentCtx(self.gctx_split, idx)

    def get_stream_ptr(self, idx) -> ctypes.c_void_p:
        self.lib.getStream.argtypes = [
            ctypes.POINTER(GctxSplitStruct),
            ctypes.c_int,
        ]
        self.lib.getStream.restype = ctypes.c_void_p
        stream = self.lib.getStream(self.gctx_split, idx)
        return stream

    def sync_stream(self, idx):
        self.lib.syncStream.argtypes = [
            ctypes.POINTER(GctxSplitStruct),
            ctypes.c_int,
        ]
        self.lib.syncStream.restype = None
        self.lib.syncStream(self.gctx_split, idx)
