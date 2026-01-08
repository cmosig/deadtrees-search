from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """
    Load YAML config into a dict.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_model_cfg(cfg: dict, model_id: str | None = None) -> dict:
    models = cfg.get("models") or []
    if not models:
        raise ValueError("No models defined in config.")
    if model_id is None:
        return models[0]
    for m in models:
        if m.get("id") == model_id:
            return m
    raise ValueError(f"Model id '{model_id}' not found in config.")
