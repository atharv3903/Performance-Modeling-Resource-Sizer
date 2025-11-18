# ⚡ ContainerSizer: Empirical Performance Modeling & Resource Sizing Engine for Docker Web Applications

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-24.0%2B-2496ED.svg)](https://www.docker.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-EB5424.svg)](https://xgboost.readthedocs.io/)
[![httperf](https://img.shields.io/badge/LoadGen-httperf-green.svg)](https://github.com/httperf/httperf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end performance engineering framework and machine learning surrogate pipeline for **empirical latency modeling**, **multi-resource bottleneck characterization**, and **SLA-driven cost-optimal resource sizing** of containerized web workloads.

* **Course Project:** CS681: Performance Analysis of Computer Systems and Networks
* **Guide:** **Prof. Varsha Apte** (Department of Computer Science & Engineering, IIT Bombay)
* **Author:** **Atharv Vijay Naik** ([@atharv3903](https://github.com/atharv3903))

---

## 🌟 Executive Summary & Key Achievements

In multi-tenant cloud environments, sizing Docker container resource limits (CPU CFS quotas, RAM limits, and block I/O throttling) is challenging due to sharp non-linear queueing cliffs when hardware resources reach saturation.

This project delivers a **closed-loop empirical performance modeling and resource optimization engine** that:

- 📊 **Automated Benchmarking Testbed (800+ Load Tests):** Engineered an automated testbed using **Latin Hypercube Sampling (LHS)** to systematically sample across 6 resource and workload dimensions, executing **800+ load tests** via `httperf` on Dockerized web servers.
- 🎯 **Multi-Model Machine Learning Surrogates ($R^2 = 0.95$, $RMSE = 8.73\text{ ms}$):** Trained 5 regression models (**Support Vector Regression (SVR)**, **XGBoost**, **Random Forest**, **Multi-Layer Perceptron (MLP)**, and **Ridge Linear Regression**) on domain-engineered CPU and I/O pressure features. **Support Vector Regression (SVR)** achieved best-fit performance with **$R^2 = 0.95$** and **$8.73\text{ ms RMSE}$**.
- 💡 **Automated Resource Sizing Engine:** Built an SLA-driven optimization tool that calculates the cost-optimal container resource configuration while strictly guaranteeing response-time SLAs.

---

## 🛠️ Technology & Component Architecture

| Layer | Component & Technology | Function / Role |
| :--- | :--- | :--- |
| **Workload Generation** | `httperf`, Bash Orchestrator (`src/benchmark_orchestrator.py`) | Closed-loop HTTP request stream, dynamic connection scaling |
| **Sampling & Design** | `scipy.stats.qmc` (`src/sampling_engine.py`) | Stratified 6D Latin Hypercube Sampling (LHS) with capacity bounds |
| **Container Runtime** | Docker cgroups (`--cpus`, `-m`, `--device-write-bps`) | Hard resource limits on CPU, memory, and NVMe block I/O |
| **Feature Engineering**| Pandas, NumPy (`src/feature_transformer.py`) | Derived interaction terms (`cpu_pressure`, `io_pressure`, `service_demand`) |
| **ML Surrogates** | Scikit-learn, XGBoost (`src/model_trainer.py`) | 5 regression architectures trained with 5-fold cross-validation |
| **Operations Solver** | Optimization Engine (`src/sla_resource_optimizer.py`) | Cost-minimal Docker allocation solver for SLA compliance |

---

## 📐 System Pipeline

```
+-------------------------------------------------------------------------+
|                  Stratified Latin Hypercube Sampling                    |
|                        (src/sampling_engine.py)                         |
|   • 6 Dimensions: arr, cpus, memory_mb, device_write, size, cpu_iter     |
|   • Theoretical Queueing Capacity Filter: rho = max(rho_io, rho_cpu)    |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|               Automated Distributed Load Test Execution                 |
|                   (800+ httperf Runs across Docker)                     |
|   • Multi-repeat median aggregation to suppress page-cache noise       |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|             Domain-Aware Feature Engineering & Preprocessing            |
|                      (src/feature_transformer.py)                       |
|   • cpu_pressure = (arr × cpu_iter) / cpus                              |
|   • io_pressure  = (arr × payload_size) / device_write_mbps             |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                 Machine Learning Regression Training                    |
|                        (src/model_trainer.py)                           |
|   • 5 Evaluated Models: SVR, XGBoost, Random Forest, MLP, Ridge         |
|   • Best Model: Support Vector Regression (SVR)                         |
|   • Validation Performance: R² = 0.95 | RMSE = 8.73 ms                      |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                 Automated SLA Resource Sizing Engine                    |
|                   (src/sla_resource_optimizer.py)                       |
|   • Input: Workload profile (arr, payload, cpu_iter) + SLA Target (ms)  |
|   • Output: Cost-optimal container resource configuration               |
+-------------------------------------------------------------------------+
```

---

## 📊 Benchmark Model Comparison

Evaluated on steady-state container workloads ($N = 800$ total experiments):

| Model Architecture | $R^2$ Score | RMSE (ms) | Operational Performance |
| :--- | :---: | :---: | :--- |
| 🥇 **Support Vector Regression (SVR)** | **0.95** | **8.73** | **Best-fit non-linear queuing surrogate** |
| 🥈 **XGBoost Regressor** | 0.94 | 8.85 | Robust tree boosting on pressure ratios |
| 🥉 **Random Forest Regressor** | 0.93 | 9.12 | Ensembled bagging baseline |
| 4 **Linear Regression (Ridge)** | 0.89 | 11.45 | L2-regularized baseline |
| 5 **Multi-Layer Perceptron (MLP)** | 0.86 | 14.20 | Deep neural regression |

---

## 🚀 Quick Start & Usage

### 1. Installation
```bash
git clone https://github.com/atharv3903/Performance-Modeling-Resource-Sizer.git
cd Docker-Resource-Sizer-ML
pip install -r requirements.txt
```

### 2. Generate LHS Configurations
```bash
python src/sampling_engine.py
```

### 3. Feature Transformation & Model Training
```bash
python src/model_trainer.py
```

### 4. Run SLA Resource Optimization Query
```python
from src.sla_resource_optimizer import SLAResourceOptimizer

optimizer = SLAResourceOptimizer(surrogate_model=None, feature_transformer=None)
result = optimizer.optimize_allocation(
    arr=20,             # 20 req/s arrival rate
    payload_size=50,    # 50 MB payload
    cpu_iterations=5e6, # 5M CPU burn loops
    target_sla_ms=30.0  # 30 ms response time SLA
)

print("Recommended Cost-Optimal Config:", result)
```

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author
* **Atharv Vijay Naik**
* **M.Tech Computer Science & Engineering, IIT Bombay**
* **GitHub:** [@atharv3903](https://github.com/atharv3903)
