Project: Open-vocabulary search over drone orthophotos

Goal
- Build a minimal prototype that embeds 512x512 patches from orthophotos (EPSG:3857), indexes a subset, and provides a CLI to return the top 3 matching orthophotos for a text query.

Data & Paths
- Orthophotos: /net/data_ssd/tree_mortality_orthophotos/deadtreesintegrated/orthophotos_cog
- Embedding output: /scratch/cmosig/deadtrees_cog_embeddings
- Orthophoto ID: derived from filename; use consistently for metadata, embeddings, and search results.

Environment
- Conda env: /net/home/cmosig/miniconda3/envs/env_conda/
- GPU batching expected; assume rasterio and PyTorch stack available in the env.

Prototype Plan (minimal scope)
- Choose encoder: start with OpenCLIP ViT-H/14 (laion2b_s32b_b79k) for both text and image.
- Patching: generate deterministic 512x512 pixel windows (single scale) on a grid; skip nodata windows.
- Embedding pipeline: read patch with rasterio windowed IO, resize to model input if needed, batch encode, L2-normalize, store float16 embeddings plus metadata (orthophoto_id, x0,y0,x1,y1, epsg=3857, model_id).
- Storage: write embeddings + metadata per orthophoto to /scratch/cmosig/deadtrees_cog_embeddings (e.g., Parquet for metadata, npy/memmap for vectors).
- Indexing: build FAISS or hnswlib index over the subset embeddings (cosine via normalized vectors).
- CLI search: script that encodes a text query, searches index, and prints top 3 orthophoto IDs (and optional patch coords).

Todo (initial)
- [x] Identify subset of orthophotos to index first (currently: 1000_5b3298972b6a08001185f89b.tif through 1004_60ca4773eade0f00079b5826.tif).
- [x] Scaffold repo structure (pipeline scripts, configs, index/search utilities).
- [x] Implement patch grid generator for 512x512 EPSG:3857 imagery with nodata skipping.
- [ ] Implement embedding script using OpenCLIP in the provided conda env; write embeddings/metadata to /scratch/cmosig/deadtrees_cog_embeddings.
- [ ] Build ANN index over the subset embeddings (one scale/model).
- [ ] Implement CLI search that returns top 3 orthophoto IDs (plus patch info) for a text query.
- [ ] Add a small config file documenting paths, model, patch size, and subset selection.
- [ ] (Optional) Set cache env to scratch for faster model loads (see scripts/use_scratch_cache.sh).
