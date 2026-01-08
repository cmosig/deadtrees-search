#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import faiss
import numpy as np
from tqdm import tqdm

from deadtrees_search.config import ensure_dir, load_config


def load_embeddings(root: Path, ortho_ids: List[str]):
    all_embeddings = []
    all_metadata = []
    for oid in tqdm(ortho_ids, desc="load embeddings", unit="ortho"):
        ortho_dir = root / oid
        emb_path = ortho_dir / "embeddings.npy"
        meta_path = ortho_dir / "metadata.csv"
        if not emb_path.exists() or not meta_path.exists():
            print(f"[warn] missing embeddings or metadata for {oid}")
            continue
        embeddings = np.load(emb_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
        if len(reader) != embeddings.shape[0]:
            print(
                f"[warn] count mismatch for {oid}: embeds={embeddings.shape[0]} meta={len(reader)}"
            )
            n = min(len(reader), embeddings.shape[0])
            embeddings = embeddings[:n]
            reader = reader[:n]
        all_embeddings.append(embeddings)
        all_metadata.extend(reader)
    if not all_embeddings:
        raise RuntimeError("No embeddings found to build index.")
    stacked = np.concatenate(all_embeddings, axis=0)
    return stacked, all_metadata


def write_metadata(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_index(embeddings: np.ndarray, metric: str, output_path: Path):
    dim = embeddings.shape[1]
    if metric.lower() in {"ip", "inner_product", "cosine"}:
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexFlatL2(dim)
    emb32 = embeddings.astype(np.float32)
    index.add(emb32)
    faiss.write_index(index, str(output_path))
    print(
        f"[done] index written to {output_path} with {index.ntotal} vectors (dim={dim})"
    )


def parse_args():
    ap = argparse.ArgumentParser(description="Build ANN index from embeddings.")
    ap.add_argument(
        "--config",
        type=str,
        default="configs/prototype.yaml",
        help="Path to config YAML.",
    )
    ap.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Model id from config to use (defaults to first in list).",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    from deadtrees_search.config import get_model_cfg

    model_cfg = get_model_cfg(cfg, args.model_id)
    model_id = model_cfg.get("id", model_cfg.get("name", "model"))

    emb_root = Path(cfg["embedding_output_dir"]) / model_id
    subset = cfg.get("orthophoto_subset") or []
    ortho_ids = [Path(o).stem for o in subset]
    if not ortho_ids:
        ortho_ids = sorted(
            p.name for p in emb_root.iterdir() if (p / "embeddings.npy").exists()
        )
    if not ortho_ids:
        raise RuntimeError(f"No embeddings found in {emb_root}")

    embeddings, metadata = load_embeddings(emb_root, ortho_ids)

    index_dir = ensure_dir(Path(cfg["index_output_dir"]) / model_id)
    index_path = index_dir / "index.faiss"
    metadata_path = index_dir / "metadata.csv"

    build_index(embeddings, cfg["index"]["metric"], index_path)
    write_metadata(metadata_path, metadata)
    print(f"[done] metadata written to {metadata_path} ({len(metadata)} rows)")


if __name__ == "__main__":
    main()
