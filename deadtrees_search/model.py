from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import open_clip
import torch


@dataclass
class ModelBundle:
    model: torch.nn.Module
    preprocess: object
    tokenizer: object
    device: torch.device
    model_id: str


def load_open_clip_model(model_cfg: dict, device_id: int | None = None) -> ModelBundle:
    """
    Load OpenCLIP model and preprocessing pipeline.
    """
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
    )


@torch.no_grad()
def encode_texts(bundle: ModelBundle, texts: list[str]) -> torch.Tensor:
    tokens = bundle.tokenizer(texts).to(bundle.device)
    feats = bundle.model.encode_text(tokens)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats
