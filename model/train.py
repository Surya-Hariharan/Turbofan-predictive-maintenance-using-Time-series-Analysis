from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from model.evaluate import evaluate_model
from model.kgat import KGAT
from model.loader import KGATDataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)

    data_loader = KGATDataLoader(
        data_dir=args.data_dir,
        dataset=args.dataset,
        seed=args.seed,
    )

    edge_index, edge_type, edge_weight = data_loader.get_graph_tensors(device=device)

    model = KGAT(
        n_users=data_loader.n_users,
        n_items=data_loader.n_items,
        n_entities=data_loader.n_entities,
        n_relations=data_loader.n_relations,
        embedding_dim=args.embedding_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    steps_per_epoch = max(1, len(data_loader.train_cf) // args.batch_size)

    best_recall = -1.0
    best_epoch = -1
    patience = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        epoch_losses: list[float] = []

        for _ in range(steps_per_epoch):
            users_np, pos_np, neg_np = data_loader.sample_bpr_batch(args.batch_size)

            users = torch.as_tensor(users_np, dtype=torch.long, device=device)
            pos_items = torch.as_tensor(pos_np, dtype=torch.long, device=device)
            neg_items = torch.as_tensor(neg_np, dtype=torch.long, device=device)

            pos_scores, neg_scores = model(
                users,
                pos_items,
                neg_items,
                edge_index,
                edge_type,
                edge_weight,
            )
            loss = model.bpr_loss(
                pos_scores,
                neg_scores,
                users,
                pos_items,
                neg_items,
                l2_reg=args.l2_reg,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss encountered at epoch {epoch}: {loss.item()}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)

            optimizer.step()

            epoch_losses.append(float(loss.item()))

        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

        epoch_seconds = time.perf_counter() - epoch_start
        log_message = f"Epoch {epoch:03d} | loss={avg_loss:.6f} | t={epoch_seconds:.2f}s"

        if epoch % args.eval_every == 0:
            metrics = evaluate_model(
                model,
                data_loader,
                edge_index,
                edge_type,
                edge_weight,
                k_values=(5, 10, 20),
            )

            recall_10 = metrics["recall@10"]
            log_message += (
                f" | P@10={metrics['precision@10']:.4f}"
                f" R@10={recall_10:.4f}"
                f" NDCG@10={metrics['ndcg@10']:.4f}"
            )

            if recall_10 > best_recall:
                best_recall = recall_10
                best_epoch = epoch
                patience = 0
                checkpoint_dir = Path(args.checkpoint_dir)
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                checkpoint_path = checkpoint_dir / f"kgat_{args.dataset}.pt"
                torch.save(model.state_dict(), checkpoint_path)
                log_message += " | best"
            else:
                patience += 1

        print(log_message)

        if patience >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    # Demonstrate recommendation output.
    sample_user = min(data_loader.train_user_dict.keys())
    top_items = model.recommend(
        user_id=sample_user,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=edge_weight,
        topk=10,
        exclude_items=data_loader.train_user_dict.get(sample_user, set()),
    )
    print(f"recommend({sample_user}) -> {top_items}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a simplified KGAT model with BPR.")
    parser.add_argument("--data-dir", default="data/kg", help="Directory containing train/test/KG files")
    parser.add_argument("--dataset", default="FD001")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2-reg", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--checkpoint-dir", default="model/checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    train(parser.parse_args())
