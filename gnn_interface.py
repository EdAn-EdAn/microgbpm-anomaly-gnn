"""
MicroGBPM Anomaly GNN Interface.

Provides the 2-layer Graph Attention Network (GAT) and Graph Convolutional
Network (GCN) architectures used for Root Cause Localization (RCL) across
microservice dependency graphs, along with topological edge calibration
and snapshot ranking helpers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomGCNLayer(nn.Module):
    """
    Custom Graph Convolutional Network (GCN) layer in native PyTorch.

    Implements symmetric degree-normalized message passing:
        H^(l+1) = D_tilde^(-1/2) * A_tilde * D_tilde^(-1/2) * H^(l) * W^(l)
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        a_tilde = adj + torch.eye(num_nodes, device=x.device, dtype=x.dtype)
        degree = torch.sum(a_tilde, dim=1)
        d_inv_sqrt = torch.pow(degree + 1e-9, -0.5)
        norm_adj = d_inv_sqrt.unsqueeze(1) * a_tilde * d_inv_sqrt.unsqueeze(0)
        return torch.mm(norm_adj, self.linear(x))


class CustomGATLayer(nn.Module):
    """
    Custom Graph Attention Network (GAT) layer in native PyTorch.

    Computes dynamic attention weights between connected microservice nodes
    based on their telemetry metric feature correlations.
    """

    def __init__(self, in_features: int, out_features: int, alpha: float = 0.2) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a_src = nn.Parameter(torch.empty(size=(out_features, 1)))
        self.a_dst = nn.Parameter(torch.empty(size=(out_features, 1)))

        nn.init.xavier_uniform_(self.W.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.a_src.data, gain=1.414)
        nn.init.xavier_uniform_(self.a_dst.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        num_nodes = x.size(0)
        a_tilde = adj + torch.eye(num_nodes, device=x.device, dtype=x.dtype)

        h = self.W(x)
        attn_src = torch.mm(h, self.a_src)
        attn_dst = torch.mm(h, self.a_dst)
        logits = self.leakyrelu(attn_src + attn_dst.t())

        zero_mask = torch.full_like(logits, -9e15)
        masked_logits = torch.where(a_tilde > 0, logits, zero_mask)
        attention = F.softmax(masked_logits, dim=1)
        h_prime = torch.mm(attention, h)
        return h_prime, attention


class MicroGBPM_GNN(nn.Module):
    """
    2-layer multi-hop Root Cause Localization (RCL) GNN model.

    Supports both dynamic Graph Attention (GAT) and symmetric Graph
    Convolution (GCN) backbones to score candidate root-cause microservices.
    """

    def __init__(self, in_features: int, hidden_features: int = 16, use_gat: bool = True) -> None:
        super().__init__()
        self.use_gat = use_gat
        layer_cls = CustomGATLayer if use_gat else CustomGCNLayer
        self.layer1 = layer_cls(in_features, hidden_features)
        self.layer2 = layer_cls(hidden_features, hidden_features)
        self.classifier = nn.Linear(hidden_features, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.use_gat:
            h, _ = self.layer1(x, adj)
            h = F.relu(h)
            h, attn = self.layer2(h, adj)
            h = F.relu(h)
        else:
            h = F.relu(self.layer1(x, adj))
            h = F.relu(self.layer2(h, adj))
            attn = None

        scores = self.classifier(h).squeeze(-1)
        probs = F.softmax(scores, dim=0)
        return probs, attn


def zscore_normalize(features: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply per-feature Z-score normalization across service nodes."""
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, unbiased=False, keepdim=True)
    return (features - mean) / (std + eps)


def load_snapshot_tensors(snapshot_path: str | Path) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    """
    Load a sanitized MicroGBPM graph snapshot JSON into node IDs,
    normalized feature tensor X, and directed adjacency matrix A.
    """
    with open(snapshot_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)

    nodes = snapshot["nodes"]
    service_ids = [node["id"] for node in nodes]
    id_to_idx: Dict[str, int] = {sid: idx for idx, sid in enumerate(service_ids)}

    feature_rows = []
    for node in nodes:
        feats = node["features"]
        feature_rows.append([float(v) for v in feats.values()])

    x = torch.tensor(feature_rows, dtype=torch.float32)
    x = zscore_normalize(x)

    n = len(service_ids)
    adj = torch.zeros((n, n), dtype=torch.float32)
    for edge in snapshot["edges"]:
        src = id_to_idx.get(edge["source"])
        dst = id_to_idx.get(edge["target"])
        if src is not None and dst is not None:
            adj[src, dst] = float(edge.get("weight", 1.0))

    return service_ids, x, adj


@torch.no_grad()
def rank_root_causes(
    model: MicroGBPM_GNN,
    x: torch.Tensor,
    adj: torch.Tensor,
    service_ids: List[str],
) -> List[Tuple[str, float]]:
    """Run forward inference and return services sorted by root-cause probability."""
    model.eval()
    probs, _ = model(x, adj)
    ranked = sorted(
        zip(service_ids, probs.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked


if __name__ == "__main__":
    snapshot_file = Path(__file__).with_name("anomalous_graph_snapshot.json")
    services, node_features, adjacency = load_snapshot_tensors(snapshot_file)
    torch.manual_seed(42)
    gnn = MicroGBPM_GNN(in_features=node_features.size(1), hidden_features=16, use_gat=True)
    ranking = rank_root_causes(gnn, node_features, adjacency, services)
    print(f"Loaded {len(services)} services from {snapshot_file.name} (untrained demo weights):")
    for rank, (svc, prob) in enumerate(ranking[:5], start=1):
        print(f"  #{rank}: {svc:<24s} score={prob:.4f}")
