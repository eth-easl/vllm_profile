import torch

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
    "GEMM": GEMM
}