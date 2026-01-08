from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

try:
    import open_clip  # type: ignore
except ImportError:
    open_clip = None

try:
    from huggingface_hub import hf_hub_download  # type: ignore
except ImportError:
    hf_hub_download = None

try:
    from transformers import CLIPModel, CLIPProcessor  # type: ignore
except ImportError:
    CLIPModel = None  # type: ignore
    CLIPProcessor = None  # type: ignore


@dataclass
class ModelBundle:
    model: torch.nn.Module
    preprocess: object | None
    tokenizer: object | None
    device: torch.device
    model_id: str
    provider: str
    processor: object | None = None  # for HF CLIP


def load_open_clip_model(model_cfg: dict, device_id: int | None = None) -> ModelBundle:
    """
    Load OpenCLIP model and preprocessing pipeline.
    """
    if open_clip is None:
        raise ImportError("open_clip_torch is required for provider=open_clip.")
    device_str = model_cfg.get("device", "cpu")
    if device_str == "cuda" and device_id is not None:
        torch.cuda.set_device(device_id)
    device = torch.device(device_str)

    model_name = model_cfg["name"]
    pretrained = model_cfg["pretrained"]

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()

    model_id = f"open_clip__{model_name}__{pretrained}"
    return ModelBundle(
        model=model,
        preprocess=preprocess,
        tokenizer=tokenizer,
        device=device,
        model_id=model_id,
        provider="open_clip",
    )


def load_remoteclip_openclip(
    model_cfg: dict, device_id: int | None = None
) -> ModelBundle:
    """
    Load RemoteCLIP checkpoints published in OpenCLIP format from chendelong/RemoteCLIP.
    Expects model_cfg to contain:
      - arch: e.g., "ViT-L-14", "ViT-B-32", "RN50"
      - cache_dir (optional): where to store downloaded checkpoints
      - device: cuda/cpu
    """
    if open_clip is None or hf_hub_download is None:
        raise ImportError(
            "open_clip_torch and huggingface_hub are required for remoteclip_openclip provider."
        )

    arch = model_cfg.get("arch")
    if not arch:
        raise ValueError(
            "remoteclip_openclip provider requires 'arch' (e.g., ViT-L-14)."
        )
    device_str = model_cfg.get("device", "cpu")
    if device_str == "cuda" and device_id is not None:
        torch.cuda.set_device(device_id)
    device = torch.device(device_str)

    model, _, preprocess = open_clip.create_model_and_transforms(arch, device=device)
    tokenizer = open_clip.get_tokenizer(arch)

    ckpt_filename = f"RemoteCLIP-{arch}.pt"
    ckpt_path = hf_hub_download(
        repo_id=model_cfg.get("repo_id", "chendelong/RemoteCLIP"),
        filename=ckpt_filename,
        cache_dir=model_cfg.get("cache_dir"),
    )
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()

    model_id = model_cfg.get("id", f"remoteclip_{arch}")
    return ModelBundle(
        model=model,
        preprocess=preprocess,
        tokenizer=tokenizer,
        device=device,
        model_id=model_id,
        provider="remoteclip_openclip",
    )


def load_hf_clip_model(model_cfg: dict, device_id: int | None = None) -> ModelBundle:
    """
    Load CLIP model via Hugging Face transformers (e.g., RemoteCLIP checkpoints).
    """
    if CLIPModel is None or CLIPProcessor is None:
        raise ImportError("transformers is required for provider=hf_clip.")
    device_str = model_cfg.get("device", "cpu")
    if device_str == "cuda" and device_id is not None:
        torch.cuda.set_device(device_id)
    device = torch.device(device_str)

    hf_id = model_cfg["hf_id"]
    model = CLIPModel.from_pretrained(hf_id).to(device)
    processor = CLIPProcessor.from_pretrained(hf_id)
    model.eval()

    model_id = f"hf_clip__{hf_id}"
    return ModelBundle(
        model=model,
        preprocess=None,
        tokenizer=None,
        device=device,
        model_id=model_id,
        provider="hf_clip",
        processor=processor,
    )


def load_model(model_cfg: dict, device_id: int | None = None) -> ModelBundle:
    provider = model_cfg.get("provider", "open_clip")
    if provider == "open_clip":
        return load_open_clip_model(model_cfg, device_id=device_id)
    if provider == "hf_clip":
        return load_hf_clip_model(model_cfg, device_id=device_id)
    if provider == "remoteclip_openclip":
        return load_remoteclip_openclip(model_cfg, device_id=device_id)
    raise ValueError(f"Unknown model provider: {provider}")


@torch.no_grad()
def encode_texts(bundle: ModelBundle, texts: list[str]) -> torch.Tensor:
    if bundle.provider in {"open_clip", "remoteclip_openclip"}:
        tokens = bundle.tokenizer(texts).to(bundle.device)  # type: ignore[arg-type]
        feats = bundle.model.encode_text(tokens)
    elif bundle.provider == "hf_clip":
        assert bundle.processor is not None
        enc = bundle.processor(
            text=texts, return_tensors="pt", padding=True, truncation=True
        )
        enc = {k: v.to(bundle.device) for k, v in enc.items()}
        feats = bundle.model.get_text_features(**enc)
    else:
        raise ValueError(f"Unsupported provider: {bundle.provider}")
    feats = F.normalize(feats, dim=-1)
    return feats


@torch.no_grad()
def encode_images(bundle: ModelBundle, pil_images: List) -> torch.Tensor:
    if bundle.provider in {"open_clip", "remoteclip_openclip"}:
        imgs = torch.stack([bundle.preprocess(img) for img in pil_images]).to(
            bundle.device
        )
        feats = bundle.model.encode_image(imgs)
    elif bundle.provider == "hf_clip":
        assert bundle.processor is not None
        enc = bundle.processor(images=pil_images, return_tensors="pt", padding=True).to(
            bundle.device
        )
        feats = bundle.model.get_image_features(**enc)
    else:
        raise ValueError(f"Unsupported provider: {bundle.provider}")
    feats = F.normalize(feats, dim=-1)
    return feats
