#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import numpy as np
import rasterio
import torch
from tqdm import tqdm

from deadtrees_search.config import ensure_dir, get_model_cfg, load_config
from deadtrees_search.model import encode_images, load_model
from deadtrees_search.patches import PatchMetadata, iter_patches
from pipeline import build_index as bi


def embed_orthophoto(
    tif_path: Path,
    orthophoto_id: str,
    cfg: dict,
    model_cfg: dict,
    bundle,
    device_id: int,
    output_dir: Path,
):
    patch_size = int(cfg["patch"]["size"])
    stride = int(cfg["patch"]["stride"])
    gsd_cm = cfg["patch"].get("gsd_cm")
    target_gsd_m = gsd_cm / 100 if gsd_cm else None
    nodata_threshold = float(cfg["patch"]["nodata_threshold"])
    epsg = cfg["patch"]["epsg"]

    out_dir = output_dir / orthophoto_id
    ensure_dir(out_dir)

    embeddings: List[torch.Tensor] = []
    metadata_rows: List[PatchMetadata] = []

    batch_images = []
    batch_meta = []
    batch_size = int(model_cfg.get("batch_size", 8))

    # rough expected patch count (ignores nodata skips) and compute window/stride
    with rasterio.open(tif_path) as src:
        width, height = src.width, src.height
        resx, resy = src.res

    if target_gsd_m:
        window_w = max(1, int(round(patch_size * target_gsd_m / resx)))
        window_h = max(1, int(round(patch_size * target_gsd_m / resy)))
        stride_w = max(1, int(round(stride * target_gsd_m / resx)))
        stride_h = max(1, int(round(stride * target_gsd_m / resy)))
    else:
        window_w = window_h = patch_size
        stride_w = stride_h = stride

    nx = max((width - window_w) // stride_w + 1, 0)
    ny = max((height - window_h) // stride_h + 1, 0)
    total_patches = nx * ny

    pbar = tqdm(
        total=total_patches,
        desc=f"patches {orthophoto_id}",
        unit="patch",
        leave=False,
    )

    for idx, (img, meta) in enumerate(
        iter_patches(
            tif_path,
            orthophoto_id=orthophoto_id,
            window_w=window_w,
            window_h=window_h,
            stride_w=stride_w,
            stride_h=stride_h,
            out_size=patch_size,
            epsg=epsg,
            nodata_threshold=nodata_threshold,
        )
    ):
        meta.patch_id = f"{orthophoto_id}_{idx:06d}"
        meta.model_id = bundle.model_id
        batch_images.append(img)
        batch_meta.append(meta)
        pbar.update(1)

        if len(batch_images) >= batch_size:
            feats = encode_batch(bundle, batch_images)
            embeddings.append(feats)
            metadata_rows.extend(batch_meta)
            batch_images, batch_meta = [], []

    # flush remaining
    if batch_images:
        feats = encode_batch(bundle, batch_images)
        embeddings.append(feats)
        metadata_rows.extend(batch_meta)

    pbar.close()

    if not embeddings:
        print(f"[skip] No valid patches for {orthophoto_id}")
        return

    all_embeds = torch.cat(embeddings, dim=0).cpu().half().numpy()
    np.save(out_dir / "embeddings.npy", all_embeds)
    write_metadata_csv(out_dir / "metadata.csv", metadata_rows)
    print(f"[done] {orthophoto_id}: {all_embeds.shape[0]} patches")


def encode_batch(bundle, batch_images: List[torch.Tensor]) -> torch.Tensor:
    return encode_images(bundle, batch_images)


def write_metadata_csv(path: Path, rows: List[PatchMetadata]) -> None:
    fieldnames = [
        "patch_id",
        "orthophoto_id",
        "x0",
        "y0",
        "x1",
        "y1",
        "epsg",
        "model_id",
        "file_path",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def parse_args():
    ap = argparse.ArgumentParser(description="Embed orthophoto patches.")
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
        "--limit",
        type=int,
        default=None,
        help="Only embed the first N orthophotos from the subset list.",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip orthophotos that already have embeddings.npy in the output dir.",
    )
    ap.add_argument(
        "--no-rebuild-index",
        action="store_true",
        help="Do not rebuild the FAISS index after embedding.",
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

    model_cfg = get_model_cfg(cfg, args.model_id)
    model_id = model_cfg.get("id", model_cfg.get("name", "model"))

    output_dir = ensure_dir(Path(cfg["embedding_output_dir"]) / model_id)
    bundle = load_model(model_cfg, device_id=args.device_id)

    data_root = Path(cfg["data_root"])
    orthos = cfg.get("orthophoto_subset") or []
    if not orthos:
        orthos = sorted(
            [p.name for p in data_root.glob("*.tif")]
            + [p.name for p in data_root.glob("*.tiff")]
        )
    if not orthos:
        print(f"[warn] no .tif/.tiff files found in {data_root}")
        return

    processed = 0
    for name in orthos:
        tif_path = data_root / name
        if not tif_path.exists():
            print(f"[warn] missing file: {tif_path}")
            continue
        ortho_id = tif_path.stem
        out_dir = output_dir / ortho_id
        if args.skip_existing and (out_dir / "embeddings.npy").exists():
            print(f"[skip] embeddings already exist for {ortho_id}")
            continue
        if args.limit is not None and processed >= args.limit:
            break
        embed_orthophoto(
            tif_path=tif_path,
            orthophoto_id=ortho_id,
            cfg=cfg,
            model_cfg=model_cfg,
            bundle=bundle,
            device_id=args.device_id,
            output_dir=output_dir,
        )
        processed += 1

    if args.no_rebuild_index:
        print("[info] skipping index rebuild (--no-rebuild-index set)")
        return

    # Rebuild index with whatever embeddings exist in the output dir
    print("[index] rebuilding FAISS index...")
    emb_root = Path(cfg["embedding_output_dir"]) / model_id
    ortho_ids = [Path(o).stem for o in cfg.get("orthophoto_subset") or []]
    if not ortho_ids:
        ortho_ids = sorted(
            p.name for p in emb_root.iterdir() if (p / "embeddings.npy").exists()
        )
    if not ortho_ids:
        print(f"[warn] no embeddings found in {emb_root}; index not rebuilt.")
        return
    embeddings, metadata = bi.load_embeddings(emb_root, ortho_ids)
    index_dir = ensure_dir(Path(cfg["index_output_dir"]) / model_id)
    index_path = index_dir / "index.faiss"
    metadata_path = index_dir / "metadata.csv"
    bi.build_index(embeddings, cfg["index"]["metric"], index_path)
    bi.write_metadata(metadata_path, metadata)
    print(f"[index] done. metadata written to {metadata_path} ({len(metadata)} rows)")


if __name__ == "__main__":
    main()
