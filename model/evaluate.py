from __future__ import annotations

import math

import numpy as np
import torch


def precision_at_k(pred: list[int], gt: set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(pred[:k]) & gt) / float(k)


def recall_at_k(pred: list[int], gt: set[int], k: int) -> float:
    if not gt:
        return 0.0
    return len(set(pred[:k]) & gt) / float(len(gt))


def ndcg_at_k(pred: list[int], gt: set[int], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(pred[:k], start=1):
        if item in gt:
            dcg += 1.0 / math.log2(rank + 1.0)

    ideal_hits = min(len(gt), k)
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


@torch.no_grad()
def evaluate_model(
    model,
    data_loader,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_weight: torch.Tensor,
    k_values: list[int] | tuple[int, ...] = (5, 10, 20),
) -> dict[str, float]:
    model.eval()

    valid_users = [u for u in data_loader.test_user_dict.keys() if data_loader.test_user_dict[u]]
    if not valid_users:
        return {f"precision@{k}": 0.0 for k in k_values} | {
            f"recall@{k}": 0.0 for k in k_values
        } | {f"ndcg@{k}": 0.0 for k in k_values}

    metrics = {
        "precision": {k: [] for k in k_values},
        "recall": {k: [] for k in k_values},
        "ndcg": {k: [] for k in k_values},
    }

    max_k = max(k_values)
    for user in valid_users:
        gt = data_loader.test_user_dict[user]
        seen = data_loader.train_user_dict.get(user, set())

        pred = model.recommend(
            user_id=user,
            edge_index=edge_index,
            edge_type=edge_type,
            edge_weight=edge_weight,
            topk=max_k,
            exclude_items=seen,
        )

        for k in k_values:
            metrics["precision"][k].append(precision_at_k(pred, gt, k))
            metrics["recall"][k].append(recall_at_k(pred, gt, k))
            metrics["ndcg"][k].append(ndcg_at_k(pred, gt, k))

    summary: dict[str, float] = {}
    for k in k_values:
        summary[f"precision@{k}"] = float(np.mean(metrics["precision"][k]))
        summary[f"recall@{k}"] = float(np.mean(metrics["recall"][k]))
        summary[f"ndcg@{k}"] = float(np.mean(metrics["ndcg"][k]))

    return summary
