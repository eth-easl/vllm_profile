import ctypes
import torch

# Define the struct in ctypes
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


class ComputeKernel:
    def __init__(self, num_floats: int, shared_lib: str, device: torch.device):
        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init compute memory function
        self.lib.init_compute_memory.argtypes = [ctypes.c_int]
        self.lib.init_compute_memory.restype = ctypes.POINTER(ComputeKernelData)

        # set method header of the compute kernel function
        self.lib.run_compute_kernel.argtypes = [
            ctypes.POINTER(ComputeKernelData),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
        ]
        self.lib.run_compute_kernel.restype = None

        # set method of the free compute memory functions
        self.lib.free_compute_memory.argtypes = [
            ctypes.POINTER(ComputeKernelData)
        ]
        self.lib.free_compute_memory.restype = None

        # initialize input data and move it to device
        self.compute_kernel_data = self.lib.init_compute_memory(num_floats)

    def run(
        self, num_tb: int, num_threads_per_block: int, num_itrs: int
    ) -> None:
        self.lib.run_compute_kernel(
            self.compute_kernel_data, num_tb, num_threads_per_block, num_itrs
        )


class CopyKernel:
    def __init__(self, num_floats: int, shared_lib: str, device: torch.device):
        self.lib = ctypes.CDLL(shared_lib)

        # set method header from init compute memory function
        self.lib.init_copy_memory.argtypes = [ctypes.c_int]
        self.lib.init_copy_memory.restype = ctypes.POINTER(CopyKernelData)

        # set method header of the compute kernel function
        self.lib.run_copy_kernel.argtypes = [
            ctypes.POINTER(CopyKernelData),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_longlong
        ]
        self.lib.run_copy_kernel.restype = None

        # set method of the free compute memory functions
        self.lib.free_copy_memory.argtypes = [
            ctypes.POINTER(CopyKernelData)
        ]
        self.lib.free_copy_memory.restype = None

        # initialize input data and move it to device
        self.copy_kernel_data = self.lib.init_copy_memory(num_floats)

    def run(
        self, num_tb: int, num_threads_per_block: int, num_floats: int, num_itrs: int
    ) -> None:
        self.lib.run_copy_kernel(
            self.copy_kernel_data, num_tb, num_threads_per_block, num_floats, num_itrs
        )


class GEMM:
    def __init__(self, dim1: list, dim2: list, device: torch.device):
        self.mm1 = torch.randn(dim1).to(device)
        self.mm2 = torch.randn(dim2).to(device)
        print(f"*********** ARGS: {dim1}, {dim2}, {device}")

    def run(self, stream: torch.cuda.Stream):
        print(f"RUN!")
        with torch.cuda.stream(stream):
            self.mm3 = torch.mm(self.mm1, self.mm2)


kernel_name_dict = {
    "GEMM": GEMM,
    "ComputeKernel": ComputeKernel,
    "CopyKernel": CopyKernel
}
