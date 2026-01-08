import yaml
from pathlib import Path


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
