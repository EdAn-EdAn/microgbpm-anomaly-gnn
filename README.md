



<p align="center">
  <img src="hero_banner.svg" alt="MicroGBPM Anomaly Root Cause GNN Banner" width="100%" />
</p>

<h1 align="center">MicroGBPM: Anomaly Root Cause Localization GNN</h1>

<p align="center">
  <strong>2-Layer Graph Attention Network (GAT) with topological Self-Time features to isolate cascading microservice faults.</strong>
</p>

<p align="center">
  <a href="explainer_demo.mp4"><img src="https://github.com/user-attachments/assets/7d5e565a-cf1e-4279-8ea7-f28fb19b0292" width="85%" alt="MicroGBPM 4:3 Ligne-Claire Explainer Video Preview" /></a>
</p>

<p align="center">
  <em>Click the preview above to watch the full 4:3 (1280×960) architecture explainer video (<code>explainer_demo.mp4</code>).</em>
</p>

---

## Overview

In distributed microservice architectures, a single downstream latency spike (such as a `2000ms` delay in `paymentservice`) propagates upstream, causing `checkoutservice` and `frontend` to exhibit inflated total latencies. Resilience mechanisms such as circuit breakers and rate limiters further distort raw telemetry signals.

**MicroGBPM** resolves this cascading ambiguity by combining:
1. **Topological Feature Derivation (Strategy A, $F = 3$):** Separates inherited child wait time from local execution time via **Total Latency ($L_i$)**, **Self-Time ($L_i^{\text{self}} = \max(0, L_i - \sum_{j \in \mathcal{C}(i)} L_j)$)**, and **Self-Time Ratio ($R_i^{\text{self}}$)**.
2. **2-Layer Multi-Hop Graph Attention (Strategy B):** Replaces fixed symmetric degree-normalized convolutions (`CustomGCNLayer`) with dynamic telemetry-weighted attention (`CustomGATLayer`) across 2-hop dependency paths.

<p align="center">
  <img src="architecture_diagram.svg" alt="MicroGBPM 4-Stage Pipeline Architecture" width="100%" />
</p>

---

## Verified Benchmark Performance

All metrics below are directly reproduced from [`experimental_results_summary.json`](experimental_results_summary.json) and [`GNN_Evaluation_Walkthrough.md`](GNN_Evaluation_Walkthrough.md) on the **31-class DeathStarBench Social Network** benchmark (random baseline: `3.2%`) and the **Google Online Boutique** chaos testbed.

<p align="center">
  <img src="performance_metrics.svg" alt="MicroGBPM Benchmark Performance" width="100%" />
</p>

### Multi-Seed Comparative Evaluation (DeathStarBench)

| Model Architecture | Features | Hit@1 (Mean ± Std) | Hit@3 (Mean ± Std) | MRR (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| **1-Layer GAT (Raw Latency)** | $F = 1$ | 51.43% ± 4.98% | 60.06% ± 3.95% | 0.589 ± 0.043 |
| **2-Layer GCN (Topological)** | $F = 3$ | 65.19% ± 0.46% | 77.91% ± 0.35% | 0.736 ± 0.002 |
| **2-Layer GAT / MicroGBPM** | $F = 3$ | **68.58% ± 2.85%** | **80.10% ± 0.45%** | **0.761 ± 0.015** |

- **Large-Scale DSB Generalization (24,800 train / 6,200 unseen test traces):** `70.8%` Hit@1, `80.4%` Hit@3, `0.775` MRR.
- **Google Online Boutique Chaos Benchmark (`chaos-payment-delay.yaml`):** `60.0%` Hit@1, `80.0%` Hit@3, `0.717` MRR.
- **Calibration Hyperparameter Stability:** Across $\gamma \in [0.0, 3.0]$ and $\beta \in [0.0, 1.0]$, Hit@3 remains stable between `80.11%` and `80.65%`.

---

## Quickstart

### 1. Run GNN Root-Cause Ranking on the Sample Incident Snapshot

```bash
python gnn_interface.py
```

`gnn_interface.py` loads [`anomalous_graph_snapshot.json`](anomalous_graph_snapshot.json), applies per-feature Z-score normalization, constructs the directed adjacency matrix $A$, and runs `MicroGBPM_GNN` (`CustomGATLayer` / `CustomGCNLayer`).

### 2. Compute $F=3$ Topological Features or Extract Live Prometheus Telemetry

```bash
python graph_extractor_interface.py
```

Set `MICROGBPM_PROMETHEUS_URL` (default `http://localhost:9090/api/v1/query`) when extracting live CPU/memory/latency snapshots from a Kubernetes cluster running [`chaos-payment-delay.yaml`](chaos-payment-delay.yaml).

---

## Repository Contents (Flat Root)

| File | Description |
| :--- | :--- |
| [`gnn_interface.py`](gnn_interface.py) | Sanitized PyTorch `CustomGCNLayer`, `CustomGATLayer`, `MicroGBPM_GNN`, and snapshot ranking API |
| [`graph_extractor_interface.py`](graph_extractor_interface.py) | Environment-configurable Prometheus telemetry extractor and $F=3$ topological feature builder |
| [`anomalous_graph_snapshot.json`](anomalous_graph_snapshot.json) | 10-service Online Boutique incident graph captured during `payment-delay-2000ms` |
| [`chaos-payment-delay.yaml`](chaos-payment-delay.yaml) | Chaos Mesh `NetworkChaos` manifest injecting a `2000ms` delay on `paymentservice` |
| [`experimental_results_summary.json`](experimental_results_summary.json) | Multi-seed, $\gamma/\beta$ sensitivity, and Online Boutique benchmark metrics |
| [`GNN_Evaluation_Walkthrough.md`](GNN_Evaluation_Walkthrough.md) | Detailed comparative analysis of Strategy A, B, and C evaluations |
| [`hero_banner.svg`](hero_banner.svg) | Pure SVG hero banner with live incident call graph |
| [`architecture_diagram.svg`](architecture_diagram.svg) | Pure SVG 4-stage MicroGBPM pipeline diagram |
| [`performance_metrics.svg`](performance_metrics.svg) | Pure SVG multi-seed benchmark comparison chart |
| [`download.svg`](download.svg) | Training & Z-score dataflow schematic |
| [`explainer_demo.mp4`](explainer_demo.mp4) | 4:3 (`1280×960` @ 30fps) Ligne-Claire architecture explainer video |
| [`explainer_preview.gif`](explainer_preview.gif) | Inline animated preview GIF (`640×480`) |

---

## License

MIT License — see [`LICENSE`](LICENSE).
