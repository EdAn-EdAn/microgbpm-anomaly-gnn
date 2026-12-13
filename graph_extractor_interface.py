"""
MicroGBPM Telemetry Graph Extractor Interface.

Provides a clean, environment-configurable interface for extracting
microservice dependency graphs from Prometheus telemetry and deriving
topological execution features (Total Latency, Self-Time, Self-Time Ratio)
for downstream Graph Neural Network Root Cause Localization.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

DEFAULT_PROMETHEUS_URL = os.environ.get("MICROGBPM_PROMETHEUS_URL", "http://localhost:9090/api/v1/query")

BOUTIQUE_SERVICES: List[str] = [
    "frontend",
    "checkoutservice",
    "paymentservice",
    "cartservice",
    "currencyservice",
    "emailservice",
    "productcatalogservice",
    "recommendationservice",
    "shippingservice",
    "adservice",
]

BOUTIQUE_DEPENDENCIES: List[Tuple[str, str]] = [
    ("frontend", "checkoutservice"),
    ("frontend", "productcatalogservice"),
    ("frontend", "recommendationservice"),
    ("frontend", "cartservice"),
    ("checkoutservice", "paymentservice"),
    ("checkoutservice", "cartservice"),
    ("checkoutservice", "emailservice"),
    ("checkoutservice", "shippingservice"),
    ("checkoutservice", "currencyservice"),
]


def query_prometheus(
    query: str,
    prometheus_url: str = DEFAULT_PROMETHEUS_URL,
    timeout_s: float = 5.0,
) -> List[Dict[str, Any]]:
    """Query a Prometheus instant-query endpoint and return metric results."""
    try:
        response = requests.get(prometheus_url, params={"query": query}, timeout=timeout_s)
        response.raise_for_status()
        return response.json().get("data", {}).get("result", [])
    except requests.RequestException as exc:
        print(f"Warning: Prometheus query failed ({exc}); returning empty series.")
        return []


def compute_topological_features(
    total_latency_ms: Dict[str, float],
    edges: Iterable[Tuple[str, str]],
    eps: float = 1e-6,
) -> Dict[str, Dict[str, float]]:
    """
    Derive the F=3 topological feature vector per service:
      1. total_latency_ms (L_i)
      2. self_time_ms     (L_i^self = max(0, L_i - sum_{j in children(i)} L_j))
      3. self_time_ratio  (R_i^self = L_i^self / (L_i + eps))
    """
    children_map: Dict[str, List[str]] = {svc: [] for svc in total_latency_ms}
    for src, dst in edges:
        if src in children_map:
            children_map[src].append(dst)

    derived: Dict[str, Dict[str, float]] = {}
    for svc, total_lat in total_latency_ms.items():
        child_sum = sum(total_latency_ms.get(child, 0.0) for child in children_map.get(svc, []))
        self_time = max(0.0, total_lat - child_sum)
        self_ratio = self_time / (total_lat + eps)
        derived[svc] = {
            "total_latency_ms": round(total_lat, 4),
            "self_time_ms": round(self_time, 4),
            "self_time_ratio": round(self_ratio, 6),
        }
    return derived


def build_telemetry_snapshot(
    incident_name: str = "payment-delay-2000ms",
    namespace: str = "boutique",
    prometheus_url: str = DEFAULT_PROMETHEUS_URL,
    services: Optional[List[str]] = None,
    dependencies: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Extract an incident graph snapshot from Prometheus metrics and topology."""
    svc_list = services or BOUTIQUE_SERVICES
    dep_list = dependencies or BOUTIQUE_DEPENDENCIES

    graph: Dict[str, Any] = {
        "metadata": {
            "incident": incident_name,
            "timestamp": int(time.time()),
            "framework": "MicroGBPM",
        },
        "nodes": [],
        "edges": [],
    }

    for service in svc_list:
        cpu_query = f'rate(container_cpu_usage_seconds_total{{namespace="{namespace}", pod=~"{service}.*"}}[5m])'
        mem_query = f'container_memory_usage_bytes{{namespace="{namespace}", pod=~"{service}.*"}}'
        cpu_res = query_prometheus(cpu_query, prometheus_url=prometheus_url)
        mem_res = query_prometheus(mem_query, prometheus_url=prometheus_url)

        cpu_val = float(cpu_res[0]["value"][1]) if cpu_res else 0.0
        mem_val = float(mem_res[0]["value"][1]) if mem_res else 0.0

        graph["nodes"].append(
            {
                "id": service,
                "features": {
                    "cpu_usage_rate": cpu_val,
                    "memory_bytes": mem_val,
                },
            }
        )

    for source, target in dep_list:
        graph["edges"].append(
            {
                "source": source,
                "target": target,
                "weight": 1.0,
                "is_anomalous_path": source == "checkoutservice" and target == "paymentservice",
            }
        )

    return graph


def save_snapshot(graph: Dict[str, Any], output_path: str | Path) -> Path:
    """Serialize a telemetry graph snapshot to JSON."""
    dest = Path(output_path)
    with open(dest, "w", encoding="utf-8") as handle:
        json.dump(graph, handle, indent=4)
    return dest


if __name__ == "__main__":
    sample_latencies = {
        "frontend": 2120.0,
        "checkoutservice": 2095.0,
        "paymentservice": 2010.0,
        "cartservice": 18.0,
        "currencyservice": 12.0,
        "emailservice": 15.0,
        "productcatalogservice": 10.0,
        "recommendationservice": 11.0,
        "shippingservice": 14.0,
        "adservice": 9.0,
    }
    topo = compute_topological_features(sample_latencies, BOUTIQUE_DEPENDENCIES)
    print("Sample F=3 topological features for key path:")
    for svc in ("frontend", "checkoutservice", "paymentservice"):
        print(f"  {svc:<18s} -> {topo[svc]}")
