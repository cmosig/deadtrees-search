from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from deadtrees_search.model import encode_texts, load_open_clip_model


def load_metadata(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    return reader


def load_resources(cfg: dict, device_id: int):
    t0 = time.time()
    print("[init] loading model...")
    bundle = load_open_clip_model(cfg["model"], device_id=device_id)
    print(f"[init] model loaded in {time.time() - t0:.2f}s on device {bundle.device}")

    index_path = Path(cfg["index_output_dir"]) / "index.faiss"
    metadata_path = Path(cfg["index_output_dir"]) / "metadata.csv"

    if not index_path.exists():
        raise FileNotFoundError(f"Index not found: {index_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    t_load = time.time()
    print("[init] loading index and metadata...")
    metadata = load_metadata(metadata_path)
    index = faiss.read_index(str(index_path))
    print(
        f"[init] index+metadata loaded in {time.time() - t_load:.2f}s "
        f"(vectors={index.ntotal}, dim={index.d})"
    )
    return bundle, index, metadata


def search_with_resources(
    query: str,
    top_k: int,
    bundle,
    index,
    metadata,
    per_orthophoto_max: int | None = None,
) -> List[Tuple[str, dict]]:
    t_enc = time.time()
    text_feat = encode_texts(bundle, [query]).cpu().numpy().astype(np.float32)
    print(f"[search] text encoded in {time.time() - t_enc:.2f}s")

    t_search = time.time()
    scores, ids = index.search(text_feat, min(max(top_k * 10, top_k), index.ntotal))
    print(f"[search] ANN search in {time.time() - t_search:.4f}s")

    per_orthophoto_max = per_orthophoto_max or top_k
    agg = {}
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        row = metadata[idx]
        oid = row["orthophoto_id"]
        entry = agg.setdefault(oid, {"best_score": float(score), "rows": []})
        if score > entry["best_score"]:
            entry["best_score"] = float(score)
        if len(entry["rows"]) < per_orthophoto_max:
            entry["rows"].append({**row, "_score": float(score)})
    ranked = sorted(agg.items(), key=lambda kv: kv[1]["best_score"], reverse=True)[
        :top_k
    ]
    return ranked
