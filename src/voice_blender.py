"""Weighted interpolation blender for Supertonic 3 JSON voice styles."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT / "models"
_LOCAL_CONFIG_PATH = ROOT / "config" / "raka_voices.json"
DEFAULT_CONFIG_PATH = _LOCAL_CONFIG_PATH if _LOCAL_CONFIG_PATH.is_file() else ROOT / "config" / "raka_voices.example.json"


def _load_style_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Voice style JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("style_ttl", "style_dp"):
        if key not in data or "dims" not in data[key] or "data" not in data[key]:
            raise ValueError(f"Invalid Supertonic voice style JSON ({key}): {path}")
    return data


def _to_array(tensor_obj: dict) -> np.ndarray:
    arr = np.asarray(tensor_obj["data"], dtype=np.float32)
    return arr.reshape(*tensor_obj["dims"])


def blend_voice_styles(
    weights: dict[str, float],
    output_path: Path,
    voice_styles_dir: Path | None = None,
    persona: str = "Raka",
    profile_id: str | None = None,
) -> Path:
    """Compute weighted linear interpolation of style_ttl and style_dp tensors and save JSON."""
    if not weights:
        raise ValueError("Blend weights dictionary cannot be empty")
    total_weight = sum(float(w) for w in weights.values())
    if total_weight <= 0:
        raise ValueError("Sum of blend weights must be positive")

    styles_dir = voice_styles_dir or (DEFAULT_MODELS_DIR / "voice_styles")
    ttl_acc: np.ndarray | None = None
    dp_acc: np.ndarray | None = None
    ttl_dims: list[int] | None = None
    dp_dims: list[int] | None = None

    normalized_weights: dict[str, float] = {}
    for preset_name, raw_weight in weights.items():
        w = float(raw_weight) / total_weight
        normalized_weights[preset_name] = round(w, 6)
        payload = _load_style_json(styles_dir / f"{preset_name}.json")
        ttl = _to_array(payload["style_ttl"])
        dp = _to_array(payload["style_dp"])
        if ttl_dims is None:
            ttl_dims = list(payload["style_ttl"]["dims"])
            dp_dims = list(payload["style_dp"]["dims"])
            ttl_acc = np.zeros_like(ttl, dtype=np.float32)
            dp_acc = np.zeros_like(dp, dtype=np.float32)
        else:
            if list(payload["style_ttl"]["dims"]) != ttl_dims or list(payload["style_dp"]["dims"]) != dp_dims:
                raise ValueError(f"Incompatible tensor dims in preset {preset_name}")
        ttl_acc += ttl * w
        dp_acc += dp * w

    assert ttl_acc is not None and dp_acc is not None and ttl_dims is not None and dp_dims is not None
    blended = {
        "style_ttl": {
            "dims": ttl_dims,
            "data": ttl_acc.tolist(),
            "type": "float32",
        },
        "style_dp": {
            "dims": dp_dims,
            "data": dp_acc.tolist(),
            "type": "float32",
        },
        "metadata": {
            "persona": persona,
            "profile_id": profile_id,
            "blend_weights": normalized_weights,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(blended, ensure_ascii=False), encoding="utf-8")
    return output_path


def blend_all_profiles(
    config_path: Path = DEFAULT_CONFIG_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    force: bool = False,
) -> list[Path]:
    """Generate blended voice JSONs under models/blended/ for all configured profiles."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    persona = cfg.get("persona_id", cfg.get("persona", "Raka"))
    styles_dir = models_dir / "voice_styles"
    created: list[Path] = []
    for profile_id, profile in cfg["profiles"].items():
        out_path = Path(profile["style_file"])
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        if out_path.is_file() and not force:
            created.append(out_path)
            continue
        blend_voice_styles(
            weights=profile["blend"],
            output_path=out_path,
            voice_styles_dir=styles_dir,
            persona=persona,
            profile_id=profile_id,
        )
        created.append(out_path)
    return created


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--force", action="store_true", help="Overwrite existing blended styles")
    args = parser.parse_args()
    paths = blend_all_profiles(args.config, args.models_dir, force=args.force)
    print(json.dumps({"blended_files": [str(p) for p in paths]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
