import ctypes

# Define the struct in ctypes
class SleepKernelData(ctypes.Structure):
    _fields_ = [
        ("stream", ctypes.c_void_p),
    ]
class ComputeKernelData(ctypes.Structure):
    _fields_ = [
        ("d_a", ctypes.c_void_p),
        ("d_b", ctypes.c_void_p),
        ("d_c", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
    ]

class CopyKernelData(ctypes.Structure):
    _fields_ = [
        ("d_in", ctypes.c_void_p),
        ("d_out", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
    ]

class SleepKernel:
    def __init__(self, shared_lib: str):
        self.lib = ctypes.CDLL(shared_lib)

        # set method header for init sleep kernel function
        self.lib.init_sleep.argtypes = None
        self.lib.init_sleep.restype = ctypes.POINTER(SleepKernelData)

        # set method header for sleep kernel
        self.lib.run_sleep_kernel.argtypes = [ctypes.POINTER(SleepKernelData), ctypes.c_longlong]
        self.lib.run_sleep_kernel.restype = None

        # set method for the free sleep kernel function
        self.lib.free_sleep.argtypes = [ctypes.POINTER(SleepKernelData)]
        self.lib.free_sleep.restype = None
        
        # initialize sleep kernel data
        self.sleep_kernel_data = self.lib.init_sleep()
    
    def run(self, num_tb: int, num_threads_per_block: int, num_itrs: int) -> None:
        self.lib.run_sleep_kernel(self.sleep_kernel_data, num_tb, num_threads_per_block, num_itrs)

class ComputeKernel:
    def __init__(self, num_floats: int, shared_lib: str, stream: ctypes.c_void_p, gctx_index: int):
        print(f"At compute kernel, with idx {gctx_index}")
        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init compute memory function
        self.lib.init_compute_memory.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.init_compute_memory.restype = ctypes.POINTER(ComputeKernelData)

        # set method header of the compute kernel function
        self.lib.run_compute_kernel.argtypes = [
            ctypes.c_char_p, # kernel_name
            ctypes.POINTER(ComputeKernelData), # ckd
            ctypes.c_int, # num_tb
            ctypes.c_int, # num_threads_per_tb
            ctypes.c_longlong # num_iters
        ]
        self.lib.run_compute_kernel.restype = None

        # set method of the free compute memory functions
        self.lib.free_compute_memory.argtypes = [
            ctypes.POINTER(ComputeKernelData)
        ]
        self.lib.free_compute_memory.restype = None

        print(f"Before calling init compute")

        # initialize input data and move it to device
        self.compute_kernel_data = self.lib.init_compute_memory(num_floats, stream)

    def run(
        self, kernel_name: str, num_tb: int, num_threads_per_block: int, num_itrs: int
    ) -> None:
        self.lib.run_compute_kernel(
            kernel_name.encode("utf-8"), self.compute_kernel_data, num_tb, num_threads_per_block, num_itrs
        )

class CopyKernel:
    def __init__(self, num_floats: int, shared_lib: str, stream: ctypes.c_void_p):

        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init compute memory function
        self.lib.init_copy_memory.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p, # stream
        ]
        self.lib.init_copy_memory.restype = ctypes.POINTER(CopyKernelData)

        # set method header of the compute kernel function
        self.lib.run_copy_kernel.argtypes = [
            ctypes.POINTER(CopyKernelData), # ckd
            ctypes.c_int, # num_tb
            ctypes.c_int, # num_threads_per_tb
            ctypes.c_longlong, # num_floats
            ctypes.c_longlong, # num_itrs
        ]
        self.lib.run_copy_kernel.restype = None

        # set method of the free compute memory functions
        self.lib.free_copy_memory.argtypes = [
            ctypes.POINTER(CopyKernelData)
        ]
        self.lib.free_copy_memory.restype = None

        print(f"Before calling init copy")

        # initialize input data and move it to device
        self.copy_kernel_data = self.lib.init_copy_memory(num_floats, stream)

    def run(
        self, num_tb: int, num_threads_per_block: int, num_floats: int, num_itrs: int
    ) -> None:
        self.lib.run_copy_kernel(
            self.copy_kernel_data, num_tb, num_threads_per_block, num_floats, num_itrs
        )

kernel_name_dict = {
    "ComputeKernel": ComputeKernel,
    "CopyKernel": CopyKernel,
    "SleepKernel": SleepKernel
}
