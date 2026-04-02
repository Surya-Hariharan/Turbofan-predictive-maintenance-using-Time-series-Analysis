from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_softmax(scores: torch.Tensor, index: torch.Tensor, n_segments: int) -> torch.Tensor:
    """Softmax over scores grouped by index."""
    max_per_segment = torch.full(
        (n_segments,),
        -1e15,
        device=scores.device,
        dtype=scores.dtype,
    )
    max_per_segment.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)

    stabilized = scores - max_per_segment[index]
    exp_scores = torch.exp(stabilized)

    denom = torch.zeros((n_segments,), device=scores.device, dtype=scores.dtype)
    denom.index_add_(0, index, exp_scores)

    return exp_scores / (denom[index] + 1e-12)


class KGATAttentionLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, n_relations: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)
        self.relation_embedding = nn.Embedding(n_relations, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        src = edge_index[0]
        dst = edge_index[1]

        src_proj = self.linear(node_embeddings[src])
        dst_proj = self.linear(node_embeddings[dst])
        rel_proj = self.relation_embedding(edge_type)

        raw_attention = (src_proj * torch.tanh(dst_proj + rel_proj)).sum(dim=-1)
        raw_attention = F.leaky_relu(raw_attention, negative_slope=0.2)

        attn = segment_softmax(raw_attention, src, n_segments=node_embeddings.size(0))
        attn = self.dropout(attn)

        messages = attn.unsqueeze(-1) * edge_weight.unsqueeze(-1) * dst_proj

        out = torch.zeros(
            (node_embeddings.size(0), src_proj.size(1)),
            device=node_embeddings.device,
            dtype=node_embeddings.dtype,
        )
        out.index_add_(0, src, messages)

        return out
