from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers import KGATAttentionLayer


class KGAT(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_entities: int,
        n_relations: int,
        embedding_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_entities = n_entities

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.entity_embedding = nn.Embedding(n_entities, embedding_dim)

        self.layers = nn.ModuleList(
            [
                KGATAttentionLayer(
                    input_dim=embedding_dim,
                    output_dim=embedding_dim,
                    n_relations=n_relations,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.entity_embedding.weight)

    def compute_all_embeddings(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        base_embeddings = torch.cat(
            [self.entity_embedding.weight, self.user_embedding.weight], dim=0
        )

        all_layer_embeddings = [base_embeddings]
        current = base_embeddings

        for layer in self.layers:
            current = layer(current, edge_index, edge_type, edge_weight)
            current = F.normalize(current, p=2, dim=1)
            all_layer_embeddings.append(current)

        stacked = torch.stack(all_layer_embeddings, dim=0)
        return torch.mean(stacked, dim=0)

    def score_users_items(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        all_embeddings = self.compute_all_embeddings(edge_index, edge_type, edge_weight)

        user_nodes = self.n_entities + users
        user_vec = all_embeddings[user_nodes]
        item_vec = all_embeddings[items]

        return torch.sum(user_vec * item_vec, dim=1)

    def forward(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos_scores = self.score_users_items(
            users, pos_items, edge_index, edge_type, edge_weight
        )
        neg_scores = self.score_users_items(
            users, neg_items, edge_index, edge_type, edge_weight
        )
        return pos_scores, neg_scores

    def bpr_loss(
        self,
        pos_scores: torch.Tensor,
        neg_scores: torch.Tensor,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        l2_reg: float = 1e-5,
    ) -> torch.Tensor:
        ranking_loss = -F.logsigmoid(pos_scores - neg_scores).mean()

        user_reg = self.user_embedding(users).pow(2).sum(dim=1).mean()
        pos_reg = self.entity_embedding(pos_items).pow(2).sum(dim=1).mean()
        neg_reg = self.entity_embedding(neg_items).pow(2).sum(dim=1).mean()
        reg_loss = l2_reg * (user_reg + pos_reg + neg_reg)

        return ranking_loss + reg_loss

    @torch.no_grad()
    def recommend(
        self,
        user_id: int,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor,
        topk: int = 10,
        exclude_items: set[int] | None = None,
    ) -> list[int]:
        all_embeddings = self.compute_all_embeddings(edge_index, edge_type, edge_weight)

        user_node = self.n_entities + int(user_id)
        user_vec = all_embeddings[user_node]
        item_vec = all_embeddings[: self.n_items]

        scores = torch.matmul(item_vec, user_vec)

        if exclude_items:
            exclude_idx = torch.as_tensor(
                sorted(exclude_items),
                dtype=torch.long,
                device=scores.device,
            )
            scores[exclude_idx] = -1e15

        topk_idx = torch.topk(scores, k=topk).indices
        return [int(i) for i in topk_idx.cpu().tolist()]
