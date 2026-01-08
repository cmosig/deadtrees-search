# deadtrees-search

Open-vocabulary patch-level search over drone orthophotos. The pipeline slices orthophotos into patches, embeds them with a chosen vision-language model, builds a FAISS index, and serves a CLI and minimal web UI to query by text and browse matching patches.

## Data paths (default)
- Orthophotos: `/net/data_ssd/tree_mortality_orthophotos/deadtreesintegrated/orthophotos_cog`
- Embeddings: `/scratch/cmosig/deadtrees_cog_embeddings/<model_id>/`
- Indexes: `/scratch/cmosig/deadtrees_cog_embeddings/indexes/<model_id>/`

## Models
Configured in `configs/prototype.yaml` under `models:`. Supported providers:
- `open_clip` (e.g., `openclip_vith14`, `openclip_vitl14`)
- `remoteclip_openclip` (RemoteCLIP weights from `chendelong/RemoteCLIP`, e.g., `remoteclip_vitl14_openclip`)
- `hf_clip` (Transformers CLIPModel; for gated/private HF ids)

Select models via `--model-id` (CLI/embed) or dropdown (web).

## Environment
- Conda env: `/net/home/cmosig/miniconda3/envs/env_conda/`
- Optional cache to speed model loads: `source scripts/use_scratch_cache.sh` (sets HF_HOME, etc. to `/scratch/cmosig/...`).

## Embedding pipeline
Extracts patches (default 512 px at target 10 cm GSD), filters patches with >5% nodata, embeds on GPU, writes float16 embeddings and metadata, then rebuilds the FAISS index.

Example (OpenCLIP ViT-L/14):
```
source activate /net/home/cmosig/miniconda3/envs/env_conda/
source scripts/use_scratch_cache.sh  # optional
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python pipeline/embed_patches.py \
  --config configs/prototype.yaml \
  --device-id 0 \
  --model-id openclip_vitl14 \
  --skip-existing \
  --limit 100
```
Flags:
- `--model-id`: which model config to use (defaults to first in config).
- `--skip-existing`: skip orthophotos with existing embeddings.
- `--limit N`: embed up to N new orthophotos (skips don’t count).
- `--no-rebuild-index`: skip index rebuild (default is rebuild after embedding).

## Build index (manual)
Auto-rebuilt by the embed script; you can rebuild manually:
```
PYTHONPATH=. python pipeline/build_index.py --config configs/prototype.yaml --model-id openclip_vitl14
```

## CLI search
Interactive REPL; loads model/index once and stays alive:
```
PYTHONPATH=. python cli/search_cli.py --config configs/prototype.yaml --device-id 0 --model-id openclip_vitl14
```
Enter queries; type `exit`/`quit` or Ctrl+C to stop. Prints top-K orthophotos and up to `per_orthophoto_max` patches each.

## Web server
Minimal HTML UI with model dropdown and inline patch previews (downsampled to `search.preview_size`, default 256 px):
```
PYTHONPATH=. python server/web.py --config configs/prototype.yaml --device-id 0 --port 8090
```
Open `http://localhost:8090`, select model, enter query. Server caches models/indexes per model id; restart after re-embedding to pick up new data.

## Config highlights (`configs/prototype.yaml`)
- `patch.size/stride`: 512/512
- `patch.gsd_cm`: 10 (resample windows to ~10 cm/px)
- `patch.nodata_threshold`: 0.05 (skip patches with >5% nodata)
- `search.top_k`: 5 orthophotos; `per_orthophoto_max`: 4 patches per orthophoto; `preview_size`: 256 px.

## Notes
- For RemoteCLIP, the loader downloads `RemoteCLIP-{arch}.pt` from `chendelong/RemoteCLIP` via HF hub (uses `cache_dir` if set).
- Embedding dim: OpenCLIP H/14 = 1024, L/14 = 768. Embeddings stored as float16 (~2 KB or ~1.5 KB per patch).
- Restart the web server after embedding/index rebuilds to load the latest index.
