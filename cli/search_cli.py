#!/usr/bin/env python
from __future__ import annotations

import argparse
import time
from typing import List

from deadtrees_search.config import load_config
from deadtrees_search.searcher import (
    load_resources,
    search_with_resources,
)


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
    ap.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Model id from config to use (defaults to first).",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    top_k = args.top_k or int(cfg["search"]["top_k"])
    per_orthophoto_max = int(cfg["search"].get("per_orthophoto_max", top_k))

    bundle, index, metadata = load_resources(
        cfg, device_id=args.device_id, model_id=args.model_id
    )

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
                run_query(q, top_k, per_orthophoto_max, bundle, index, metadata)
        except KeyboardInterrupt:
            print("\n[info] Keyboard interrupt; exiting.")

    if args.single_shot:
        if not queries:
            print("No query provided.")
            return
        for query in queries:
            if query.lower() in {"exit", "quit"}:
                return
            run_query(query, top_k, per_orthophoto_max, bundle, index, metadata)
        return

    # Default: process initial queries then stay in prompt loop
    for query in queries:
        if query.lower() in {"exit", "quit"}:
            return
        run_query(query, top_k, per_orthophoto_max, bundle, index, metadata)
    prompt_loop()


def run_query(query: str, top_k: int, per_orthophoto_max: int, bundle, index, metadata):
    results = search_with_resources(
        query,
        top_k=top_k,
        bundle=bundle,
        index=index,
        metadata=metadata,
        per_orthophoto_max=per_orthophoto_max,
    )
    if not results:
        print("No results.")
        return
    print(f"Top {len(results)} orthophotos for query: {query!r}")
    for rank, (oid, info) in enumerate(results, start=1):
        print(f"{rank}. {oid} best_score={info['best_score']:.4f}")
        for prow in info["rows"]:
            x0, y0, x1, y1 = prow["x0"], prow["y0"], prow["x1"], prow["y1"]
            print(
                f"    patch={prow['patch_id']} score={prow.get('_score', 0):.4f} "
                f"bbox=({x0},{y0})-({x1},{y1})"
            )


if __name__ == "__main__":
    main()
