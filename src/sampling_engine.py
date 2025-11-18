"""
Sampling Engine for Container Resource Experiments.
Implements Stratified Latin Hypercube Sampling (LHS) with queueing capacity filtering.
"""

import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube


class ContainerConfigSampler:
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)

    def generate_lhs_samples(self, n_samples: int = 800) -> pd.DataFrame:
        """
        Generates N stratified Latin Hypercube samples across 6 resource dimensions:
        arrival_rate, cpus, memory_mb, device_write_mbps, payload_size, cpu_iterations.
        """
        sampler = LatinHypercube(d=6, seed=self.seed)
        sample = sampler.random(n=n_samples * 2)  # Oversample for capacity filtering

        arrival_rates = np.array([1, 5, 10, 20, 30, 40, 50])
        cpus_opts = np.array([0.5, 1.0, 2.0])
        mem_opts = np.array([512, 1024])
        io_opts = np.array([10, 20, 50])
        size_opts = np.array([10, 25, 50, 100, 200])
        cpu_opts = np.array([100000, 500000, 1000000, 5000000])

        arr = arrival_rates[(sample[:, 0] * len(arrival_rates)).astype(int)]
        cpus = cpus_opts[(sample[:, 1] * len(cpus_opts)).astype(int)]
        mem = mem_opts[(sample[:, 2] * len(mem_opts)).astype(int)]
        io = io_opts[(sample[:, 3] * len(io_opts)).astype(int)]
        size = size_opts[(sample[:, 4] * len(size_opts)).astype(int)]
        cpu_iter = cpu_opts[(sample[:, 5] * len(cpu_opts)).astype(int)]

        df = pd.DataFrame({
            "arr": arr,
            "cpus": cpus,
            "memory_mb": mem,
            "device_write_mbps": io,
            "payload_size": size,
            "cpu_iterations": cpu_iter
        })

        # Apply theoretical queueing capacity filter: rho = max(rho_io, rho_cpu) <= 0.85
        io_demand = (df["payload_size"] / 100.0) / df["device_write_mbps"]
        cpu_demand = df["cpu_iterations"] * 5e-8
        rho_io = df["arr"] * io_demand
        rho_cpu = (df["arr"] * cpu_demand) / df["cpus"]
        df["rho"] = np.maximum(rho_io, rho_cpu)

        filtered_df = df[df["rho"] <= 0.85].head(n_samples).reset_index(drop=True)
        return filtered_df.drop(columns=["rho"])


if __name__ == "__main__":
    sampler = ContainerConfigSampler()
    configs = sampler.generate_lhs_samples(800)
    print(f"Successfully generated {len(configs)} LHS benchmark configurations.")
