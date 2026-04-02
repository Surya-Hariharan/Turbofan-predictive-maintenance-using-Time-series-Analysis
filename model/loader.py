from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class KGATDataLoader:
    """Load CF and KG files, then expose graph tensors and BPR sampling."""

    def __init__(self, data_dir: str | Path, dataset: str = "FD001", seed: int = 42):
        self.data_dir = Path(data_dir)
        self.dataset = dataset
        self.rng = np.random.default_rng(seed)

        self.train_file = self._resolve_file(f"train_{dataset}.txt", "train.txt")
        self.test_file = self._resolve_file(f"test_{dataset}.txt", "test.txt")
        self.kg_file = self._resolve_file(f"kg_final_{dataset}.txt", "kg_final.txt")

        self.mappings = self._load_json_optional(self.data_dir / f"mappings_{dataset}.json")
        self.entity2id = self._load_json_optional(self.data_dir / f"entity2id_{dataset}.json")
        self.relation2id = self._load_json_optional(self.data_dir / f"relation2id_{dataset}.json")

        self.train_cf = self._load_cf(self.train_file)
        self.test_cf = self._load_cf(self.test_file)
        self.kg_triples = self._load_kg(self.kg_file)

        self.train_user_dict = self._build_user_dict(self.train_cf)
        self.test_user_dict = self._build_user_dict(self.test_cf)

        self.n_users = self._infer_n_users()
        self.n_items = self._infer_n_items()
        self.n_entities = self._infer_n_entities()

        self.base_n_relations = self._infer_n_relations()
        self.interact_relation_id = self.base_n_relations
        self.n_relations = self.base_n_relations + 1

        self.n_nodes = self.n_entities + self.n_users

        self._validate_sanity()

        self.item_popularity = np.bincount(
            self.train_cf[:, 1], minlength=self.n_items
        ).astype(np.int64)
        self.valid_negative_users = np.asarray(
            [
                int(user)
                for user, items in self.train_user_dict.items()
                if len(items) < self.n_items
            ],
            dtype=np.int64,
        )
        if len(self.valid_negative_users) == 0:
            raise ValueError("Unable to sample negatives: every user interacted with all items.")

        edge_index, edge_type = self._build_edge_index()
        self.edge_index_np = edge_index
        self.edge_type_np = edge_type

        self.edge_weight_np = self._build_normalized_edge_weight(edge_index)

    def _resolve_file(self, primary: str, fallback: str) -> Path:
        primary_path = self.data_dir / primary
        fallback_path = self.data_dir / fallback

        if primary_path.exists():
            return primary_path
        if fallback_path.exists():
            return fallback_path
        raise FileNotFoundError(f"Missing both {primary_path} and {fallback_path}")

    @staticmethod
    def _load_json_optional(path: Path) -> dict:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as fp:
            return json.load(fp)

    @staticmethod
    def _load_cf(path: Path) -> np.ndarray:
        pairs: list[tuple[int, int]] = []
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                user, item = line.split()
                pairs.append((int(user), int(item)))

        if not pairs:
            raise ValueError(f"No CF rows found in {path}")
        return np.asarray(pairs, dtype=np.int64)

    @staticmethod
    def _load_kg(path: Path) -> np.ndarray:
        triples: list[tuple[int, int, int]] = []
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                head, rel, tail = line.split()
                triples.append((int(head), int(rel), int(tail)))

        if not triples:
            raise ValueError(f"No KG rows found in {path}")
        return np.asarray(triples, dtype=np.int64)

    @staticmethod
    def _build_user_dict(cf: np.ndarray) -> dict[int, set[int]]:
        result: dict[int, set[int]] = {}
        for user, item in cf:
            result.setdefault(int(user), set()).add(int(item))
        return result

    def _infer_n_users(self) -> int:
        if self.mappings.get("user2id"):
            return len(self.mappings["user2id"])
        return int(max(self.train_cf[:, 0].max(), self.test_cf[:, 0].max()) + 1)

    def _infer_n_items(self) -> int:
        if self.mappings.get("item2id"):
            return len(self.mappings["item2id"])
        return int(max(self.train_cf[:, 1].max(), self.test_cf[:, 1].max()) + 1)

    def _infer_n_entities(self) -> int:
        if self.entity2id:
            return len(self.entity2id)
        return int(max(self.kg_triples[:, 0].max(), self.kg_triples[:, 2].max()) + 1)

    def _infer_n_relations(self) -> int:
        if self.relation2id:
            return len(self.relation2id)
        return int(self.kg_triples[:, 1].max() + 1)

    @staticmethod
    def _is_contiguous_ids(values: list[int] | set[int]) -> bool:
        sorted_values = sorted(int(v) for v in values)
        return sorted_values == list(range(len(sorted_values)))

    def _validate_sanity(self) -> None:
        if self.train_cf.ndim != 2 or self.train_cf.shape[1] != 2:
            raise ValueError("train_cf must have shape [N, 2].")
        if self.test_cf.ndim != 2 or self.test_cf.shape[1] != 2:
            raise ValueError("test_cf must have shape [N, 2].")
        if self.kg_triples.ndim != 2 or self.kg_triples.shape[1] != 3:
            raise ValueError("kg_triples must have shape [N, 3].")

        if self.train_cf.min() < 0 or self.test_cf.min() < 0 or self.kg_triples.min() < 0:
            raise ValueError("Negative IDs are not allowed in CF/KG files.")

        if int(self.train_cf[:, 0].max()) >= self.n_users or int(self.test_cf[:, 0].max()) >= self.n_users:
            raise ValueError("User IDs exceed n_users.")
        if int(self.train_cf[:, 1].max()) >= self.n_items or int(self.test_cf[:, 1].max()) >= self.n_items:
            raise ValueError("Item IDs exceed n_items.")
        if int(self.kg_triples[:, 0].max()) >= self.n_entities or int(self.kg_triples[:, 2].max()) >= self.n_entities:
            raise ValueError("KG entity IDs exceed n_entities.")
        if int(self.kg_triples[:, 1].max()) >= self.base_n_relations:
            raise ValueError("KG relation IDs exceed base_n_relations.")

        train_pairs = set(map(tuple, self.train_cf.tolist()))
        if len(train_pairs) != len(self.train_cf):
            raise ValueError("Duplicate user-item rows found in train split.")

        test_pairs = set(map(tuple, self.test_cf.tolist()))
        if len(test_pairs) != len(self.test_cf):
            raise ValueError("Duplicate user-item rows found in test split.")

        overlap = train_pairs & test_pairs
        if overlap:
            raise ValueError("Train/test leakage detected: overlapping user-item rows.")

        if self.mappings.get("user2id"):
            user_ids = {int(v) for v in self.mappings["user2id"].values()}
            if not self._is_contiguous_ids(user_ids):
                raise ValueError("user2id values are not contiguous from 0..N-1.")

            train_users = set(int(u) for u in self.train_user_dict.keys())
            if not user_ids.issubset(train_users):
                raise ValueError("Not all mapped users appear in the train split.")

        if self.mappings.get("item2id"):
            item_ids = {int(v) for v in self.mappings["item2id"].values()}
            if not self._is_contiguous_ids(item_ids):
                raise ValueError("item2id values are not contiguous from 0..N-1.")

        if self.entity2id:
            entity_ids = {int(v) for v in self.entity2id.values()}
            if not self._is_contiguous_ids(entity_ids):
                raise ValueError("entity2id values are not contiguous from 0..N-1.")

        if self.relation2id:
            relation_ids = {int(v) for v in self.relation2id.values()}
            if not self._is_contiguous_ids(relation_ids):
                raise ValueError("relation2id values are not contiguous from 0..N-1.")

    def get_most_popular_items(
        self,
        topk: int,
        exclude_items: set[int] | None = None,
    ) -> list[int]:
        if topk <= 0:
            return []

        excluded = exclude_items or set()
        ranked = np.argsort(-self.item_popularity)

        result: list[int] = []
        for item in ranked:
            item = int(item)
            if item in excluded:
                continue
            result.append(item)
            if len(result) >= topk:
                break

        return result

    def _build_edge_index(self) -> tuple[np.ndarray, np.ndarray]:
        edges_src: list[int] = []
        edges_dst: list[int] = []
        edge_type: list[int] = []

        # User-item edges (both directions).
        for user, item in self.train_cf:
            user_node = self.n_entities + int(user)
            item_node = int(item)

            edges_src.append(user_node)
            edges_dst.append(item_node)
            edge_type.append(self.interact_relation_id)

            edges_src.append(item_node)
            edges_dst.append(user_node)
            edge_type.append(self.interact_relation_id)

        # KG edges (both directions with same relation id for simplicity).
        for head, rel, tail in self.kg_triples:
            h = int(head)
            r = int(rel)
            t = int(tail)

            edges_src.append(h)
            edges_dst.append(t)
            edge_type.append(r)

            edges_src.append(t)
            edges_dst.append(h)
            edge_type.append(r)

        edge_index = np.asarray([edges_src, edges_dst], dtype=np.int64)
        edge_type_arr = np.asarray(edge_type, dtype=np.int64)
        return edge_index, edge_type_arr

    def _build_normalized_edge_weight(self, edge_index: np.ndarray) -> np.ndarray:
        src = edge_index[0]
        dst = edge_index[1]

        degree = np.bincount(src, minlength=self.n_nodes).astype(np.float32)
        degree = np.maximum(degree, 1.0)

        src_norm = np.power(degree[src], -0.5)
        dst_norm = np.power(degree[dst], -0.5)
        weight = src_norm * dst_norm
        return weight.astype(np.float32)

    def get_graph_tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_index = torch.as_tensor(self.edge_index_np, dtype=torch.long, device=device)
        edge_type = torch.as_tensor(self.edge_type_np, dtype=torch.long, device=device)
        edge_weight = torch.as_tensor(self.edge_weight_np, dtype=torch.float32, device=device)
        return edge_index, edge_type, edge_weight

    def sample_bpr_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sampled_users = self.rng.choice(self.valid_negative_users, size=batch_size, replace=True)

        pos_items = np.empty(batch_size, dtype=np.int64)
        neg_items = np.empty(batch_size, dtype=np.int64)

        for idx, user in enumerate(sampled_users):
            user = int(user)
            pos_pool = tuple(self.train_user_dict[user])
            pos_item = int(self.rng.choice(pos_pool))
            pos_items[idx] = pos_item

            while True:
                candidate = int(self.rng.integers(0, self.n_items))
                if candidate not in self.train_user_dict[user]:
                    neg_items[idx] = candidate
                    break

        return sampled_users, pos_items, neg_items
