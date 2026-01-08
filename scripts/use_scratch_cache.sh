#!/usr/bin/env bash
# Source this to direct model/cache downloads to /scratch/cmosig for faster I/O.

export HF_HOME=/scratch/cmosig/hf_cache
export XDG_CACHE_HOME=/scratch/cmosig/cache
export TRANSFORMERS_CACHE=/scratch/cmosig/hf_cache
export OPENCLIP_CACHE_PATH=/scratch/cmosig/hf_cache

echo "Set HF_HOME, XDG_CACHE_HOME, TRANSFORMERS_CACHE, OPENCLIP_CACHE_PATH to /scratch/cmosig"
