"""
Feature Engineering Subsystem for Container Bottleneck Characterization.
Derives domain-aware interaction terms for CPU, Block I/O, and Memory pressure.
"""

import numpy as np
import pandas as pd


class ContainerFeatureTransformer:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms raw parameters into non-linear domain interaction features.
        """
        data = df.copy()

        # Log transformations for heavily skewed inputs
        data["log_arr"] = np.log1p(data["arr"])
        data["log_size"] = np.log1p(data["payload_size"])
        data["log_cpu_iter"] = np.log1p(data["cpu_iterations"])

        # Domain interaction features
        data["service_demand"] = data["payload_size"] * data["cpu_iterations"]
        data["cpu_util_proxy"] = data["arr"] / data["cpus"]

        # Resource Pressure Ratios
        data["cpu_pressure"] = (data["arr"] * data["cpu_iterations"]) / data["cpus"]
        data["io_pressure"] = (data["arr"] * data["payload_size"]) / data["device_write_mbps"]
        data["memory_pressure"] = data["payload_size"] / data["memory_mb"]
        data["workload_intensity"] = data["arr"] * (data["cpu_iterations"] + data["payload_size"])

        # Per-request resource allocations
        data["cpu_per_request"] = data["cpus"] / data["arr"]
        data["io_per_request"] = data["device_write_mbps"] / data["arr"]

        return data
