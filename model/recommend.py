from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from model.kgat import KGAT
from model.loader import KGATDataLoader


def load_model(
    checkpoint_path: Path,
    data_loader: KGATDataLoader,
    embedding_dim: int,
    n_layers: int,
    dropout: float,
    device: torch.device,
) -> KGAT:
    model = KGAT(
        n_users=data_loader.n_users,
        n_items=data_loader.n_items,
        n_entities=data_loader.n_entities,
        n_relations=data_loader.n_relations,
        embedding_dim=embedding_dim,
        n_layers=n_layers,
        dropout=dropout,
    ).to(device)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_recommendation_frame(
    model: KGAT,
    data_loader: KGATDataLoader,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_weight: torch.Tensor,
    topk: int,
) -> pd.DataFrame:
    mappings = data_loader.mappings or {}
    user2id = mappings.get("user2id", {})
    item2id = mappings.get("item2id", {})

    id2user_raw = {int(v): k for k, v in user2id.items()}
    id2item_raw = {int(v): k for k, v in item2id.items()}

    if user2id:
        user_ids = sorted(int(v) for v in user2id.values())
    else:
        user_ids = sorted(data_loader.train_user_dict.keys())

    rows: list[dict[str, int | str | bool]] = []
    for user_id in user_ids:
        seen_items = data_loader.train_user_dict.get(user_id, set())
        is_cold_user = user_id not in data_loader.train_user_dict

        if is_cold_user:
            rec_items = data_loader.get_most_popular_items(topk=topk, exclude_items=seen_items)
        else:
            rec_items = model.recommend(
                user_id=user_id,
                edge_index=edge_index,
                edge_type=edge_type,
                edge_weight=edge_weight,
                topk=topk,
                exclude_items=seen_items,
            )

        for rank, item_id in enumerate(rec_items, start=1):
            rows.append(
                {
                    "user_id": int(user_id),
                    "user_raw": str(id2user_raw.get(int(user_id), user_id)),
                    "is_cold_user": bool(is_cold_user),
                    "rank": int(rank),
                    "item_id": int(item_id),
                    "item_raw": str(id2item_raw.get(int(item_id), item_id)),
                }
            )

    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export top-K KGAT recommendations for all users.")
    parser.add_argument("--data-dir", default="data/kg", help="Directory containing KGAT files")
    parser.add_argument("--dataset", default="FD001")
    parser.add_argument("--checkpoint", default="model/checkpoints/kgat_FD001.pt")
    parser.add_argument("--output", default="data/processed/recommendations_FD001.csv")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)

    data_loader = KGATDataLoader(data_dir=args.data_dir, dataset=args.dataset)
    edge_index, edge_type, edge_weight = data_loader.get_graph_tensors(device)

    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(
        checkpoint_path=checkpoint_path,
        data_loader=data_loader,
        embedding_dim=args.embedding_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        device=device,
    )

    rec_df = build_recommendation_frame(
        model=model,
        data_loader=data_loader,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=edge_weight,
        topk=args.topk,
    )

    rec_df.to_csv(output_path, index=False)
    print("Saved recommendations:", output_path)
    print("Rows:", len(rec_df))
    print(rec_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
