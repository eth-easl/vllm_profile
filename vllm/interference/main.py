import ctypes

# Load shared library
lib = ctypes.CDLL("/scratch/elpaul/vllm_profile/vllm/interference/build/libinterference_kernels.so")

# Define the struct in ctypes
class ComputeKernelData(ctypes.Structure):
    _fields_ = [
        ('d_a', ctypes.c_void_p),
        ('d_b', ctypes.c_void_p),
        ('d_c', ctypes.c_void_p),
        ('c', ctypes.c_void_p),
        ('stream', ctypes.c_void_p),
    ]

lib.init_compute_memory.argtypes = [ctypes.c_int]
lib.init_compute_memory.restype = ctypes.POINTER(ComputeKernelData)

lib.run_compute_kernel.argtypes = [ctypes.POINTER(ComputeKernelData), ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
lib.run_compute_kernel.restype = None

lib.free_compute_memory.argtypes = [ctypes.POINTER(ComputeKernelData)]
lib.free_compute_memory.restype = None

kernel_data = lib.init_compute_memory(1024)

lib.run_compute_kernel(kernel_data, 82, 128, 10000000)

lib.free_compute_memory(kernel_data)
