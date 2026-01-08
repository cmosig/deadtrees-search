#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from deadtrees_search.config import load_config
from deadtrees_search.model import encode_texts, load_open_clip_model


def load_metadata(path: Path):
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


def search_with_resources(query: str, top_k: int, bundle, index, metadata):
    t_enc = time.time()
    text_feat = encode_texts(bundle, [query]).cpu().numpy().astype(np.float32)
    print(f"[search] text encoded in {time.time() - t_enc:.2f}s")

    t_search = time.time()
    scores, ids = index.search(text_feat, min(max(top_k * 10, top_k), index.ntotal))
    print(f"[search] ANN search in {time.time() - t_search:.4f}s")

    agg = {}
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        row = metadata[idx]
        oid = row["orthophoto_id"]
        if oid not in agg or score > agg[oid]["score"]:
            agg[oid] = {
                "score": float(score),
                "patch_id": row["patch_id"],
                "coords": (row["x0"], row["y0"], row["x1"], row["y1"]),
            }
    ranked = sorted(agg.items(), key=lambda kv: kv[1]["score"], reverse=True)[:top_k]
    return ranked


def parse_args():
    ap = argparse.ArgumentParser(
        description="Search orthophoto embeddings with a text query."
    )
    ap.add_argument(
        "query",
        type=str,
        nargs="?",
        help="Search query text (omit to be prompted).",
    )
    ap.add_argument(
        "--config",
        type=str,
        default="configs/prototype.yaml",
        help="Path to config YAML.",
    )
    ap.add_argument(
        "--device-id",
        type=int,
        default=2,
        help="CUDA device id to use (if device=cuda).",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of orthophotos to return (default from config search.top_k).",
    )
    ap.add_argument(
        "--repl",
        action="store_true",
        help="Interactive loop; keep process alive and prompt for queries.",
    )
    ap.add_argument(
        "--preload-only",
        action="store_true",
        help="Load model/index once, then enter REPL without exiting (useful to warm GPU).",
    )
    ap.add_argument(
        "--single-shot",
        action="store_true",
        help="Run a single query and exit (otherwise stay in a prompt loop).",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    top_k = args.top_k or int(cfg["search"]["top_k"])

    bundle, index, metadata = load_resources(cfg, device_id=args.device_id)

    if args.preload_only and not args.repl and not args.query:
        print("[init] preload complete; keeping process alive. Ctrl+C to exit.")
        try:
            while True:
                time.sleep(10)
        except KeyboardInterrupt:
            return

    queries = []
    if args.query:
        queries.append(args.query)
    if args.repl:
        print("Enter queries (empty line to exit):")
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                print("\n[info] EOF received; exiting.")
                break
            if not q:
                break
            queries.append(q)
    # If not REPL, fall back to single prompt or positional query
    if not queries:
        try:
            q = input("Enter search query (or 'exit' to quit): ").strip()
            if q:
                queries.append(q)
        except EOFError:
            pass

    # REPL loop by default unless single-shot explicitly requested
    def prompt_loop():
        print("Enter queries (type 'exit' to quit):")
        try:
            while True:
                try:
                    q = input("> ").strip()
                except EOFError:
                    print("\n[info] EOF received; exiting.")
                    break
                if not q:
                    continue
                if q.lower() in {"exit", "quit"}:
                    break
                run_query(q, top_k, bundle, index, metadata)
        except KeyboardInterrupt:
            print("\n[info] Keyboard interrupt; exiting.")

    if args.single_shot:
        if not queries:
            print("No query provided.")
            return
        for query in queries:
            if query.lower() in {"exit", "quit"}:
                return
            run_query(query, top_k, bundle, index, metadata)
        return

    # Default: process initial queries then stay in prompt loop
    for query in queries:
        if query.lower() in {"exit", "quit"}:
            return
        run_query(query, top_k, bundle, index, metadata)
    prompt_loop()


def run_query(query: str, top_k: int, bundle, index, metadata):
    results = search_with_resources(
        query, top_k=top_k, bundle=bundle, index=index, metadata=metadata
    )
    if not results:
        print("No results.")
        return
    print(f"Top {len(results)} orthophotos for query: {query!r}")
    for rank, (oid, info) in enumerate(results, start=1):
        x0, y0, x1, y1 = info["coords"]
        print(
            f"{rank}. {oid} score={info['score']:.4f} patch={info['patch_id']} "
            f"bbox=({x0},{y0})-({x1},{y1})"
        )


if __name__ == "__main__":
    main()
