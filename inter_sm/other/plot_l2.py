import argparse
import matplotlib.pyplot as plt
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, required=True, help="Folder containing the txt files")
    args = parser.parse_args()
    
    files = sorted([f for f in os.listdir(args.input_folder) if f.endswith(".txt")])
    
    lats = {}
    for f in files:
        mb = round(int(f.split("_")[-1].split(".txt")[0]) * 4 / 1024 / 1024, 2)  # Convert bytes to MB
        
        with open(os.path.join(args.input_folder, f), "r") as file:
            for line in file.readlines():
                if "P90 latency for L2Kernel alone" in line:
                    p90_alone = float(line.strip().split(": ")[1].split(" ms")[0])
                if "P90 latency for L2Kernel colocated" in line:
                    p90_colocated = float(line.strip().split(": ")[1].split(" ms")[0])

        lats[0] = p90_alone
        lats[mb] = p90_colocated
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(lats.keys())), list(lats.values()), marker='o')
    
    xtick_labels = [f"{k} MB" for k in lats.keys()]
    plt.xticks(range(len(xtick_labels)), xtick_labels)
    plt.xlabel("Payload Size Interference Kernel [MB]")
    plt.ylabel("P90 Latency of custom kernel [ms]")
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.input_folder, "l2_colocation_plot.png"))
