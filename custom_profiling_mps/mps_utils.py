import os
import subprocess as sp
import sys

def start_mps():
    """Set up NVIDIA MPS (Multi-Process Service)"""
    
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['CUDA_MPS_PIPE_DIRECTORY'] = '/tmp/nvidia-mps'
    os.environ['CUDA_MPS_LOG_DIRECTORY'] = '/tmp/nvidia-log'
    
    try:
        sp.run(['nvidia-cuda-mps-control', '-d'], check=True)
        print(f"MPS control daemon started")
    except sp.CalledProcessError as e:
        print(f"Failed to start MPS control daemon: {e}")
        sys.exit(1)

def set_mps_perc(perc: int):
    print(f"Setting mps to {perc} percent")
    os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(perc)

def stop_mps():
    """Shutdown MPS control daemon"""
    print("Trying to shut down MPS control deamon")
    try:
        proc = sp.Popen(
            ['nvidia-cuda-mps-control'], 
            stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE, text=True)
        
        proc.communicate(input='quit\n', timeout=10)
        
        if proc.returncode != 0:
            raise sp.CalledProcessError(proc.returncode, 'nvidia-cuda-mps-control')
        
        print("MPS control daemon shut down")
    except sp.CalledProcessError as e:
        print(f"Error shutting down MPS: {e}")

if __name__ == '__main__':
    globals()[sys.argv[1]]()