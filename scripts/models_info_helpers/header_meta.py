"""Offline classification from the safetensors header.

Models that were never uploaded (self-trained LoRAs, private merges) can still be
labelled from the training metadata kohya/sd-scripts and ModelSpec embed in the
file header: ``modelspec.architecture``, ``ss_base_model_version``,
``ss_sd_model_name`` and friends.  Reading the header touches only the first few
kilobytes of the file, so it is safe to run before any hashing or API call.
"""
import json
import logging
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("model-companion")

MAX_HEADER_BYTES = 64 * 1024 * 1024  # sanity guard against corrupt length fields


def read_safetensors_metadata(filepath: str) -> Dict[str, str]:
    """Return the ``__metadata__`` dict of a .safetensors file (empty if none)."""
    if not filepath.lower().endswith(".safetensors"):
        return {}
    try:
        with open(filepath, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length <= 0 or length > MAX_HEADER_BYTES:
                return {}
            header = json.loads(f.read(length).decode("utf-8", errors="replace"))
        meta = header.get("__metadata__") or {}
        return {str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {}
    except Exception as e:
        logger.debug(f"Header read failed for {os.path.basename(filepath)}: {e}")
        return {}


# (substring, label) rules applied to the lowercased joined hint string.
# Order matters: the most specific names come first.
_ARCH_RULES: List[Tuple[str, str]] = [
    ("flux.2", "Flux.2"), ("flux-2", "Flux.2"), ("flux2", "Flux.2"), ("klein", "Flux.2"),
    ("flux", "Flux.1 D"),
    ("z-image", "Z-Image-Turbo"), ("zimage", "Z-Image-Turbo"),
    ("qwen", "Qwen-Image"),
    ("lumina", "Lumina"),
    ("anima", "Anima"),
    ("ernie", "Ernie-Image"),
    ("krea", "Krea"),
    ("wan", "Wan"),
    ("stable-diffusion-v3", "SD 3.5"), ("sd3", "SD 3.5"), ("sd_3", "SD 3.5"),
    ("illustrious", "Illustrious"),
    ("noob", "NoobAI"),
    ("pony", "Pony"),
    ("animagine", "SDXL 1.0"),
    ("stable-diffusion-xl", "SDXL 1.0"), ("sdxl", "SDXL 1.0"), ("sd_xl", "SDXL 1.0"),
    ("stable-diffusion-v2", "SD 2.1"), ("sd_v2", "SD 2.1"), ("sd2", "SD 2.1"),
    ("stable-diffusion-v1", "SD 1.5"), ("sd_v1", "SD 1.5"), ("sd1", "SD 1.5"), ("v1-5", "SD 1.5"),
]


def classify_base_model(meta: Dict[str, str]) -> Optional[str]:
    """Best-effort base-model label from header metadata, or None if unknown."""
    if not meta:
        return None

    # Highest-signal fields first; the model-name field is used only to refine
    # an SDXL verdict (Illustrious / Pony / NoobAI are all "sdxl" to kohya).
    primary = " ".join(str(meta.get(k, "")) for k in (
        "modelspec.architecture", "ss_base_model_version", "ss_base_model",
    )).lower()
    refine = " ".join(str(meta.get(k, "")) for k in (
        "ss_sd_model_name", "ss_sd_model_hash", "modelspec.title", "ss_output_name",
    )).lower()

    label = None
    for needle, name in _ARCH_RULES:
        if needle in primary:
            label = name
            break

    if label is None and meta.get("ss_v2", "").lower() == "true":
        label = "SD 2.1"

    if label is None:
        # Fall back to the model-name hints alone (older kohya versions).
        for needle, name in _ARCH_RULES:
            if needle in refine:
                label = name
                break

    if label == "SDXL 1.0":
        for needle, name in (("illustrious", "Illustrious"), ("noob", "NoobAI"), ("pony", "Pony")):
            if needle in refine:
                label = name
                break

    return label


def top_training_tags(meta: Dict[str, str], limit: int = 8) -> List[str]:
    """Most frequent training tags from ``ss_tag_frequency`` (informational only)."""
    raw = meta.get("ss_tag_frequency")
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return []
    counts: Dict[str, int] = {}
    for _dataset, tags in (data.items() if isinstance(data, dict) else []):
        if not isinstance(tags, dict):
            continue
        for tag, n in tags.items():
            try:
                counts[tag] = counts.get(tag, 0) + int(n)
            except (TypeError, ValueError):
                continue
    return [t for t, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:limit]]


def classify_file(filepath: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """Convenience: read header and classify. Returns (label, extras)."""
    meta = read_safetensors_metadata(filepath)
    label = classify_base_model(meta)
    extras: Dict[str, Any] = {}
    if meta:
        extras["localTags"] = top_training_tags(meta)
        for key in ("modelspec.title", "modelspec.architecture", "ss_base_model_version",
                    "ss_sd_model_name", "sshs_model_hash"):
            if meta.get(key):
                extras[key] = meta[key]
    return label, extras
