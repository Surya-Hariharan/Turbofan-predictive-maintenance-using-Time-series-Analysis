from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.evaluate import evaluate_model
from model.kgat import KGAT
from model.loader import KGATDataLoader
from src.data.ingestion import load_cmapss


@dataclass
class CheckResult:
    key: str
    ok: bool
    detail: str


def _check(cond: bool, key: str, detail: str) -> CheckResult:
    return CheckResult(key=key, ok=bool(cond), detail=detail)


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _read_pairs(path: Path, names: tuple[str, str]) -> pd.DataFrame:
    rows: list[tuple[int, int]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            a, b = line.split()
            rows.append((int(a), int(b)))
    return pd.DataFrame(rows, columns=[names[0], names[1]])


def _read_triples(path: Path) -> pd.DataFrame:
    rows: list[tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            h, r, t = line.split()
            rows.append((int(h), int(r), int(t)))
    return pd.DataFrame(rows, columns=["head", "relation", "tail"])


def _is_contiguous(values: list[int] | set[int]) -> bool:
    values_sorted = sorted(int(v) for v in values)
    return values_sorted == list(range(len(values_sorted)))


def _run_tiny_overfit_sanity(seed: int = 42) -> tuple[bool, str]:
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(prefix="kgat_tiny_") as tmp:
        data_dir = Path(tmp)

        n_users = 3
        n_items = 6

        # Keep train user histories sparse enough to ensure negatives exist.
        train_rows = [
            (0, 0), (0, 1),
            (1, 2), (1, 3),
            (2, 4),
        ]
        test_rows = [
            (0, 2),
            (1, 4),
            (2, 5),
        ]

        # Item heads stay in [0, n_items-1], tails extend entity space.
        kg_rows = [
            (0, 0, 6), (1, 0, 6),
            (2, 1, 7), (3, 1, 7),
            (4, 2, 8), (5, 2, 8),
        ]

        def write_rows(path: Path, rows: list[tuple[int, ...]]) -> None:
            with path.open("w", encoding="utf-8") as fp:
                for row in rows:
                    fp.write(" ".join(str(x) for x in row) + "\n")

        write_rows(data_dir / "train_FD001.txt", train_rows)
        write_rows(data_dir / "test_FD001.txt", test_rows)
        write_rows(data_dir / "kg_final_FD001.txt", kg_rows)

        mappings = {
            "user2id": {str(i + 1): i for i in range(n_users)},
            "item2id": {str(i + 1): i for i in range(n_items)},
        }
        entity2id = {f"item::{i + 1}": i for i in range(n_items)}
        entity2id.update({"bucket::a": 6, "bucket::b": 7, "bucket::c": 8})
        relation2id = {"has_rul_bucket": 0, "has_sensor_bucket": 1, "has_op_bucket": 2}

        (data_dir / "mappings_FD001.json").write_text(json.dumps(mappings), encoding="utf-8")
        (data_dir / "entity2id_FD001.json").write_text(json.dumps(entity2id), encoding="utf-8")
        (data_dir / "relation2id_FD001.json").write_text(json.dumps(relation2id), encoding="utf-8")

        loader = KGATDataLoader(data_dir=data_dir, dataset="FD001", seed=seed)
        device = torch.device("cpu")
        edge_index, edge_type, edge_weight = loader.get_graph_tensors(device)

        model = KGAT(
            n_users=loader.n_users,
            n_items=loader.n_items,
            n_entities=loader.n_entities,
            n_relations=loader.n_relations,
            embedding_dim=32,
            n_layers=1,
            dropout=0.0,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

        losses: list[float] = []
        for _ in range(80):
            users_np, pos_np, neg_np = loader.sample_bpr_batch(batch_size=64)
            users = torch.as_tensor(users_np, dtype=torch.long, device=device)
            pos_items = torch.as_tensor(pos_np, dtype=torch.long, device=device)
            neg_items = torch.as_tensor(neg_np, dtype=torch.long, device=device)

            pos_scores, neg_scores = model(users, pos_items, neg_items, edge_index, edge_type, edge_weight)
            loss = model.bpr_loss(pos_scores, neg_scores, users, pos_items, neg_items, l2_reg=1e-6)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.item()))

        head = float(np.mean(losses[:10]))
        tail = float(np.mean(losses[-10:]))

        ok = math.isfinite(head) and math.isfinite(tail) and (tail < head)
        detail = f"tiny-overfit loss_mean_first10={head:.4f}, loss_mean_last10={tail:.4f}"
        return ok, detail


def run_checklist(args: argparse.Namespace) -> tuple[list[CheckResult], int]:
    dataset = args.dataset
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    kg_dir = Path(args.kg_dir)

    train_raw_path_candidates = [
        raw_dir / f"train_{dataset}.txt",
        raw_dir / "CMaps" / f"train_{dataset}.txt",
    ]

    raw_train_path = next((p for p in train_raw_path_candidates if p.exists()), None)
    if raw_train_path is None:
        raise FileNotFoundError(f"Could not find train_{dataset}.txt under {raw_dir} or CMaps subdir")

    interactions_csv = processed_dir / f"interactions_{dataset}.csv"
    metadata_csv = processed_dir / f"item_metadata_{dataset}.csv"

    train_txt = kg_dir / f"train_{dataset}.txt"
    test_txt = kg_dir / f"test_{dataset}.txt"
    kg_txt = kg_dir / f"kg_final_{dataset}.txt"

    mappings_json = kg_dir / f"mappings_{dataset}.json"
    entity_json = kg_dir / f"entity2id_{dataset}.json"
    relation_json = kg_dir / f"relation2id_{dataset}.json"

    results: list[CheckResult] = []

    # 1) Raw data validation
    raw_df = load_cmapss(str(raw_train_path))
    results.append(_check(len(raw_df) > 0, "1.1.raw.readable", f"rows={len(raw_df)} from {raw_train_path}"))
    expected_cols = {"engine_id", "cycle", "op_setting_1", "sensor_1", "sensor_21"}
    results.append(_check(expected_cols.issubset(set(raw_df.columns)), "1.1.raw.columns", "core CMAPSS columns available"))

    # 1.2 / 1.3
    interactions = pd.read_csv(interactions_csv)
    mappings = _read_json(mappings_json)
    entity2id = _read_json(entity_json)
    relation2id = _read_json(relation_json)

    results.append(_check(
        int(interactions[["user", "item"]].isna().sum().sum()) == 0,
        "1.2.clean.no-null",
        "user/item columns contain no nulls",
    ))
    results.append(_check(
        int(interactions.duplicated(subset=["user", "item"]).sum()) == 0,
        "1.2.clean.no-duplicates",
        "no duplicate user-item interactions",
    ))

    user_freq = interactions.groupby("user").size()
    item_freq = interactions.groupby("item").size()
    results.append(_check(
        int(user_freq.min()) >= args.min_user_interactions,
        "1.2.clean.user-threshold",
        f"min-user-interactions={int(user_freq.min())}",
    ))
    results.append(_check(
        int(item_freq.min()) >= args.min_item_interactions,
        "1.2.clean.item-threshold",
        f"min-item-interactions={int(item_freq.min())}",
    ))

    user_ids = {int(v) for v in mappings["user2id"].values()}
    item_ids = {int(v) for v in mappings["item2id"].values()}
    entity_ids = {int(v) for v in entity2id.values()}
    relation_ids = {int(v) for v in relation2id.values()}

    results.append(_check(_is_contiguous(user_ids), "1.3.id.user2id.contiguous", f"n_users={len(user_ids)}"))
    results.append(_check(_is_contiguous(item_ids), "1.3.id.item2id.contiguous", f"n_items={len(item_ids)}"))
    results.append(_check(_is_contiguous(entity_ids), "1.3.id.entity2id.contiguous", f"n_entities={len(entity_ids)}"))
    results.append(_check(_is_contiguous(relation_ids), "1.3.id.relation2id.contiguous", f"n_relations={len(relation_ids)}"))

    # 1.4 KG checks
    metadata_df = pd.read_csv(metadata_csv)
    kg_df = _read_triples(kg_txt)

    results.append(_check(int(kg_df.isna().sum().sum()) == 0, "1.4.kg.no-null", f"triples={len(kg_df)}"))
    results.append(_check(int(kg_df.duplicated().sum()) == 0, "1.4.kg.no-duplicate-triples", "no duplicate (h,r,t) rows"))
    results.append(_check(
        all(name.startswith("has_") for name in relation2id.keys()),
        "1.4.kg.relation-normalized",
        "all relation names are normalized with has_ prefix",
    ))
    results.append(_check(
        int(len({v for v in relation2id.values()})) == int(len(relation2id)),
        "1.4.kg.relation-unique",
        "relation IDs are unique",
    ))
    results.append(_check(
        set(kg_df["head"].astype(int).tolist()).issubset(item_ids),
        "1.4.kg.heads-are-items",
        "all KG heads map to item IDs",
    ))
    results.append(_check(
        len(metadata_df["item"].unique()) == len(item_ids),
        "1.4.kg.entities-reused",
        "metadata item cardinality matches item2id cardinality",
    ))

    # 1.5 split checks
    train_df = _read_pairs(train_txt, ("user", "item"))
    test_df = _read_pairs(test_txt, ("user", "item"))

    split_ratio = len(test_df) / max(1, (len(train_df) + len(test_df)))
    results.append(_check(
        abs(split_ratio - args.test_size) <= args.split_tolerance,
        "1.5.split.ratio",
        f"test-ratio={split_ratio:.4f} target={args.test_size:.2f}",
    ))

    train_users = set(train_df["user"].astype(int).tolist())
    results.append(_check(user_ids.issubset(train_users), "1.5.split.users-in-train", "all mapped users appear in training split"))

    train_pairs = set(map(tuple, train_df.astype(int).itertuples(index=False, name=None)))
    test_pairs = set(map(tuple, test_df.astype(int).itertuples(index=False, name=None)))
    results.append(_check(len(train_pairs & test_pairs) == 0, "1.5.split.no-leakage", "no overlap between train and test interactions"))

    # 1.6 files
    expected_files = [train_txt, test_txt, kg_txt, mappings_json, entity_json, relation_json]
    for path in expected_files:
        results.append(_check(path.exists(), f"1.6.files.{path.name}", str(path)))

    # 2) Data loader checks
    loader = KGATDataLoader(data_dir=kg_dir, dataset=dataset, seed=args.seed)
    edge_index, edge_type, edge_weight = loader.get_graph_tensors(torch.device("cpu"))

    results.append(_check(loader.n_users == len(user_ids), "2.3.loader.user-count-match", f"loader.n_users={loader.n_users}"))
    results.append(_check(loader.n_entities == len(entity_ids), "2.3.loader.entity-count-match", f"loader.n_entities={loader.n_entities}"))
    results.append(_check(edge_index.shape[0] == 2, "2.2.graph.edge-index-shape", f"edge_index.shape={tuple(edge_index.shape)}"))
    results.append(_check(edge_type.shape[0] == edge_index.shape[1], "2.2.graph.edge-type-shape", f"edge_type.shape={tuple(edge_type.shape)}"))
    results.append(_check(torch.isfinite(edge_weight).all().item(), "2.2.graph.edge-weight-finite", "normalized edge weights are finite"))

    users_np, pos_np, neg_np = loader.sample_bpr_batch(batch_size=256)
    results.append(_check(int((pos_np == neg_np).sum()) == 0, "4.1.sampling.pos-neq-neg", "negative samples differ from positives"))

    # 3) model core checks
    model = KGAT(
        n_users=loader.n_users,
        n_items=loader.n_items,
        n_entities=loader.n_entities,
        n_relations=loader.n_relations,
        embedding_dim=args.embedding_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )

    results.append(_check(model.user_embedding.weight.shape[1] == args.embedding_dim, "3.1.model.embedding-dim", f"embedding_dim={args.embedding_dim}"))

    users_t = torch.as_tensor(users_np[:64], dtype=torch.long)
    pos_t = torch.as_tensor(pos_np[:64], dtype=torch.long)
    neg_t = torch.as_tensor(neg_np[:64], dtype=torch.long)

    pos_scores, neg_scores = model(users_t, pos_t, neg_t, edge_index, edge_type, edge_weight)
    all_emb = model.compute_all_embeddings(edge_index, edge_type, edge_weight)

    results.append(_check(torch.isfinite(pos_scores).all().item() and torch.isfinite(neg_scores).all().item(), "3.2.attention.no-nan", "forward scores are finite"))
    results.append(_check(tuple(all_emb.shape) == (loader.n_entities + loader.n_users, args.embedding_dim), "3.3.aggregation.output-shape", f"all_emb.shape={tuple(all_emb.shape)}"))
    results.append(_check(pos_scores.shape == neg_scores.shape, "3.4.prediction.dot-product", f"score-shape={tuple(pos_scores.shape)}"))

    # 4) optimization/stability quick pass
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses: list[float] = []
    for _ in range(args.quick_steps):
        users_np, pos_np, neg_np = loader.sample_bpr_batch(batch_size=args.batch_size)
        users_t = torch.as_tensor(users_np, dtype=torch.long)
        pos_t = torch.as_tensor(pos_np, dtype=torch.long)
        neg_t = torch.as_tensor(neg_np, dtype=torch.long)

        pos_scores, neg_scores = model(users_t, pos_t, neg_t, edge_index, edge_type, edge_weight)
        loss = model.bpr_loss(pos_scores, neg_scores, users_t, pos_t, neg_t, l2_reg=args.l2_reg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()

        losses.append(float(loss.item()))

    first_mean = float(np.mean(losses[: max(1, len(losses) // 4)]))
    last_mean = float(np.mean(losses[-max(1, len(losses) // 4) :]))

    results.append(_check(math.isfinite(first_mean) and math.isfinite(last_mean), "4.4.stability.no-nan-loss", f"first={first_mean:.4f}, last={last_mean:.4f}"))
    results.append(_check(last_mean < first_mean, "4.2.loss.decreasing", f"first={first_mean:.4f}, last={last_mean:.4f}"))

    # 5) evaluation checks
    metrics = evaluate_model(
        model=model,
        data_loader=loader,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=edge_weight,
        k_values=(5, 10),
    )

    required_metrics = {"precision@5", "recall@5", "ndcg@5", "precision@10", "recall@10", "ndcg@10"}
    results.append(_check(required_metrics.issubset(metrics.keys()), "5.1.metrics.present", f"metrics={sorted(metrics.keys())}"))
    results.append(_check(all(math.isfinite(float(v)) for v in metrics.values()), "5.1.metrics.finite", str(metrics)))

    sample_user = sorted(loader.train_user_dict.keys())[0]
    recs = model.recommend(
        user_id=sample_user,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=edge_weight,
        topk=10,
        exclude_items=loader.train_user_dict.get(sample_user, set()),
    )
    seen = loader.train_user_dict.get(sample_user, set())
    results.append(_check(len(recs) == 10 and len(set(recs)) == len(recs), "5.3.recommendations.generated", f"topk={len(recs)}"))
    results.append(_check(all(item not in seen for item in recs), "5.2.validation.no-train-leak", "recommended items exclude seen train items"))

    # 6) debugging/edge checks
    fallback = loader.get_most_popular_items(topk=5, exclude_items=set())
    results.append(_check(len(fallback) == 5, "6.3.edge.cold-user-fallback", f"fallback_top5={fallback}"))

    if args.run_overfit:
        ok, detail = _run_tiny_overfit_sanity(seed=args.seed)
        results.append(_check(ok, "6.1.quick.overfit-tiny", detail))

    failed = sum(1 for r in results if not r.ok)
    return results, failed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate KGAT readiness checklist on local artifacts and code.")
    parser.add_argument("--dataset", default="FD001")
    parser.add_argument("--raw-dir", default=str(REPO_ROOT / "data" / "raw"))
    parser.add_argument("--processed-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--kg-dir", default=str(REPO_ROOT / "data" / "kg"))

    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-item-interactions", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--split-tolerance", type=float, default=0.05)

    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2-reg", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--quick-steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--run-overfit", action="store_true", help="Also run tiny synthetic overfit sanity check.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results, failed = run_checklist(args)

    for result in results:
        status = "PASS" if result.ok else "FAIL"
        print(f"[{status}] {result.key}: {result.detail}")

    if failed:
        print(f"\nChecklist validation finished with {failed} failing checks.")
        raise SystemExit(1)

    print("\nChecklist validation finished successfully.")


if __name__ == "__main__":
    main()
