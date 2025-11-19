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

class GlobalContextInfo(ctypes.Structure):
    _fields_ = [
        ("input", ctypes.c_void_p),
        ("resources", ctypes.c_void_p),
        ("desc", ctypes.c_void_p),
        ("gctx", ctypes.c_void_p),
        ("streams", ctypes.c_void_p),
    ]

class GlobalData:
    def __init__(self, shared_lib: str, use_gcontexts: bool):
        self.lib = ctypes.CDLL(shared_lib)

        self.lib.init.argtypes = [ctypes.c_bool]
        self.lib.init.restype = ctypes.POINTER(GlobalContextInfo)

        self.global_context_info = self.lib.init(use_gcontexts)

    def get_stream_ptr(self, idx):
        self.lib.get_stream.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(GlobalContextInfo),
        ]
        self.lib.get_stream.restype = ctypes.c_void_p
        stream = self.lib.get_stream(idx, self.global_context_info)
        return stream

    def sync_stream(self, idx):
        self.lib.sync_stream.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(GlobalContextInfo),
        ]
        self.lib.sync_stream.restype = None
        self.lib.sync_stream(idx, self.global_context_info)

class SleepKernel:
    def __init__(self, shared_lib: str, global_data: GlobalData, idx: int):
        self.lib = ctypes.CDLL(shared_lib)

        # set method header for init sleep kernel function
        self.lib.init_sleep.argtypes = [
            ctypes.POINTER(GlobalContextInfo),
            ctypes.c_int
        ]
        self.lib.init_sleep.restype = ctypes.POINTER(SleepKernelData)

        # set method header for sleep kernel
        self.lib.run_sleep_kernel.argtypes = [ctypes.POINTER(SleepKernelData), ctypes.c_longlong]
        self.lib.run_sleep_kernel.restype = None

        # set method for the free sleep kernel function
        self.lib.free_sleep.argtypes = [ctypes.POINTER(SleepKernelData)]
        self.lib.free_sleep.restype = None
        
        # initialize sleep kernel data
        self.sleep_kernel_data = self.lib.init_sleep(global_data.global_context_info, idx)
    
    def run(self, num_tb: int, num_threads_per_block: int, num_itrs: int) -> None:
        self.lib.run_sleep_kernel(self.sleep_kernel_data, num_tb, num_threads_per_block, num_itrs)

class ComputeKernel:
    def __init__(self, num_floats: int, shared_lib: str, global_data: GlobalData, idx: int):
        print(f"At compute kernel, with idx {idx}")
        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init compute memory function
        self.lib.init_compute_memory.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(GlobalContextInfo),
            ctypes.c_int
        ]
        self.lib.init_compute_memory.restype = ctypes.POINTER(ComputeKernelData)

        # set method header of the compute kernel function
        self.lib.run_compute_kernel.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ComputeKernelData),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong
        ]
        self.lib.run_compute_kernel.restype = None

        # set method of the free compute memory functions
        self.lib.free_compute_memory.argtypes = [
            ctypes.POINTER(ComputeKernelData)
        ]
        self.lib.free_compute_memory.restype = None

        # initialize input data and move it to device
        self.compute_kernel_data = self.lib.init_compute_memory(num_floats, global_data.global_context_info, idx)

    def run(
        self, kernel_name: str, num_tb: int, num_threads_per_block: int, num_itrs: int, set_percentage: bool
    ) -> None:
        self.lib.run_compute_kernel(
            kernel_name.encode("utf-8"), self.compute_kernel_data, num_tb, num_threads_per_block, num_itrs, set_percentage
        )


class CopyKernel:
    def __init__(self, num_floats: int, shared_lib: str, global_data: GlobalData, idx: int):
        print(f"At copy kernel, with idx {idx}")
        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init copy memory function
        self.lib.init_copy_memory.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(GlobalContextInfo),
            ctypes.c_int
        ]
        self.lib.init_copy_memory.restype = ctypes.POINTER(CopyKernelData)

        # set method header of the copy kernel function
        self.lib.run_copy_kernel.argtypes = [
            ctypes.POINTER(CopyKernelData),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_longlong
        ]
        self.lib.run_copy_kernel.restype = None

        # set method of the free copy memory functions
        self.lib.free_copy_memory.argtypes = [
            ctypes.POINTER(CopyKernelData)
        ]
        self.lib.free_copy_memory.restype = None

        # initialize input data and move it to device
        self.copy_kernel_data = self.lib.init_copy_memory(num_floats, global_data.global_context_info, idx)

    def run(
        self, num_tb: int, num_threads_per_block: int, num_floats: int, num_itrs: int, set_percentage: bool
    ) -> None:
        self.lib.run_copy_kernel(
            self.copy_kernel_data, num_tb, num_threads_per_block, num_floats, num_itrs, set_percentage
        )

class L2Kernel:
    def __init__(self, num_floats: int, shared_lib: str, global_data: GlobalData, idx: int):
        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init copy memory function
        self.lib.init_copy_memory.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(GlobalContextInfo),
            ctypes.c_int
        ]
        self.lib.init_copy_memory.restype = ctypes.POINTER(CopyKernelData)

        # set method header of the copy kernel function
        self.lib.run_l2_kernel.argtypes = [
            ctypes.POINTER(CopyKernelData),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_longlong
        ]
        self.lib.run_l2_kernel.restype = None

        # set method of the free copy memory functions
        self.lib.free_copy_memory.argtypes = [
            ctypes.POINTER(CopyKernelData)
        ]
        self.lib.free_copy_memory.restype = None

        # initialize input data and move it to device
        self.copy_kernel_data = self.lib.init_copy_memory(num_floats, global_data.global_context_info, idx)

    def run(
        self, num_tb: int, num_threads_per_block: int, num_floats: int, num_itrs: int, set_percentage: bool
    ) -> None:
        self.lib.run_l2_kernel(
            self.copy_kernel_data, num_tb, num_threads_per_block, num_floats, num_itrs, set_percentage
        )

class SharedMemCopyKernel:
    def __init__(self, num_floats: int, shared_lib: str, global_data: GlobalData, idx: int):
        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init copy memory function
        self.lib.init_copy_memory.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(GlobalContextInfo),
            ctypes.c_int
        ]
        self.lib.init_copy_memory.restype = ctypes.POINTER(CopyKernelData)

        # set method header of the copy kernel function
        self.lib.run_shared_mem_copy_kernel.argtypes = [
            ctypes.POINTER(CopyKernelData),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong
        ]
        self.lib.run_shared_mem_copy_kernel.restype = None

        # set method of the free copy memory functions
        self.lib.free_copy_memory.argtypes = [
            ctypes.POINTER(CopyKernelData)
        ]
        self.lib.free_copy_memory.restype = None

        # initialize input data and move it to device
        self.copy_kernel_data = self.lib.init_copy_memory(num_floats, global_data.global_context_info, idx)

    def run(
        self, num_tb: int, num_threads_per_block: int, dynamic_shared_mem: int, stride: int, num_itrs: int
    ) -> None:
        self.lib.run_shared_mem_copy_kernel(
            self.copy_kernel_data, num_tb, num_threads_per_block, dynamic_shared_mem, stride, num_itrs
        )

kernel_name_dict = {
    "ComputeKernel": ComputeKernel,
    "CopyKernel": CopyKernel,
    "SleepKernel": SleepKernel,
    "L2Kernel": L2Kernel,
    "SharedMemCopyKernel": SharedMemCopyKernel
}
