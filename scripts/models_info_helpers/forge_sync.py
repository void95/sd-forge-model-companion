"""Sync fetched metadata into Forge's own ``<model>.json`` user metadata.

Forge Neo's LoRA cards build their click-to-insert prompt from
``user_metadata["activation text"]`` / ``["preferred weight"]`` and filter by
``user_metadata["sd version"]`` (``lora_preset_filter``).  Checkpoint cards read
``sd_version_str``.  Writing these keys makes trigger words work through Forge's
native card click and its built-in metadata editor, with no changes to the webui.

Merge rules (never clobber the user's own edits):
- keys are only written when missing/empty, or equal to a value we wrote earlier
  (tracked in the ``models_info`` block), so a manual edit always wins.
- unknown keys in the json are preserved untouched (Forge's editor does the same).
"""
import html
import json
import logging
import os
import re
import tempfile
from typing import Any, Dict, List, Optional

logger = logging.getLogger("model-companion")

# Fallback if modules_forge.presets cannot be imported (e.g. unit tests).
_FALLBACK_PRESETS = ["sd", "xl", "flux", "klein", "qwen", "lumina", "zit",
                     "wan", "anima", "ernie", "pid", "krea"]


def preset_choices() -> List[str]:
    try:
        from modules_forge.presets import PresetArch
        return list(PresetArch.choices())
    except Exception:
        return list(_FALLBACK_PRESETS)


# Ordered (substring, preset) rules; first match wins.  Specific names first.
_PRESET_RULES = [
    ("flux.2", "klein"), ("flux2", "klein"), ("klein", "klein"),
    ("flux", "flux"),
    ("z-image", "zit"), ("z image", "zit"), ("zimage", "zit"), ("zit", "zit"),
    ("qwen", "qwen"),
    ("lumina", "lumina"),
    ("anima", "anima"),
    ("ernie", "ernie"),
    ("krea", "krea"),
    ("wan", "wan"),
    ("pid", "pid"),
    ("illustrious", "xl"), ("pony", "xl"), ("noob", "xl"), ("animagine", "xl"),
    ("chenkin", "xl"), ("sdxl", "xl"), ("sd xl", "xl"), ("xl", "xl"),
    ("sd 1", "sd"), ("sd1", "sd"), ("sd-1", "sd"), ("1.5", "sd"), ("1.4", "sd"),
]

# Architectures Forge Neo has no preset for: leave "sd version" alone.
_UNSUPPORTED_HINTS = ("sd 3", "sd3", "sd 2", "sd2", "cascade", "hunyuan", "kolors", "pixart", "auraflow")


def to_preset_arch(base_model: Optional[str]) -> Optional[str]:
    """Map a Civitai base-model label to a Forge Neo PresetArch name."""
    if not base_model:
        return None
    label = str(base_model).strip().lower()
    if not label or label == "unknown" or label == "other":
        return None
    for hint in _UNSUPPORTED_HINTS:
        if hint in label:
            return None
    choices = preset_choices()
    for needle, preset in _PRESET_RULES:
        if needle in label and preset in choices:
            return preset
    return None


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def plain_text(value: Optional[str], limit: int = 400) -> str:
    """Strip HTML from a remote description into a short, safe plain string."""
    if not value:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", str(value)))
    text = _WS_RE.sub(" ", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "…"
    return text


def user_metadata_path(model_path: str) -> str:
    base, _ = os.path.splitext(model_path)
    return base + ".json"


def read_user_metadata(model_path: str) -> Dict[str, Any]:
    path = user_metadata_path(model_path)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logger.warning(f"Could not read Forge user metadata {path}: {e}")
        return {}


def write_user_metadata(model_path: str, data: Dict[str, Any]) -> None:
    path = user_metadata_path(model_path)
    dir_name = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)


def _empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() == "unknown"
    return False


def _may_write(user_md: Dict[str, Any], ours: Dict[str, Any], key: str) -> bool:
    """We may write ``key`` if it is empty or still holds the value we wrote before."""
    current = user_md.get(key)
    if _empty(current):
        return True
    return ours.get(key) is not None and current == ours.get(key)


def sync_user_metadata(model_path: str, sidecar: Dict[str, Any], model_type: str) -> bool:
    """Merge sidecar info into Forge's <model>.json. Returns True if written."""
    if not sidecar:
        return False
    user_md = read_user_metadata(model_path)
    ours = user_md.get("models_info") if isinstance(user_md.get("models_info"), dict) else {}
    new_ours: Dict[str, Any] = {}
    changed = False

    def put(key: str, value: Any):
        nonlocal changed
        if _empty(value):
            return
        if _may_write(user_md, ours, key) and user_md.get(key) != value:
            user_md[key] = value
            changed = True
        if user_md.get(key) == value:
            new_ours[key] = value

    mt = str(model_type).lower()
    is_lora = "lora" in mt
    is_checkpoint = "checkpoint" in mt
    preset = to_preset_arch(sidecar.get("baseModel"))

    if is_lora:
        words = sidecar.get("trainedWords") or []
        if isinstance(words, str):
            words = [words]
        words = [str(w).strip() for w in words if str(w).strip()]
        put("activation text", ", ".join(words))
        put("sd version", preset)
    elif is_checkpoint:
        put("sd_version_str", preset)
    # VAE / embeddings: Forge has no version key for them; description + notes only.

    put("description", plain_text(sidecar.get("description")))

    url = sidecar.get("externalUrl") or ""
    if url:
        notes = str(user_md.get("notes") or "")
        if url not in notes:
            user_md["notes"] = (notes + "\n" if notes.strip() else "") + url
            changed = True

    block = {
        "source": sidecar.get("source", ""),
        "model_id": sidecar.get("model_id"),
        "version_id": sidecar.get("version_id"),
        "baseModel": sidecar.get("baseModel", ""),
        **new_ours,
    }
    if user_md.get("models_info") != block:
        user_md["models_info"] = block
        changed = True

    if changed:
        try:
            write_user_metadata(model_path, user_md)
        except Exception as e:
            logger.warning(f"Could not write Forge user metadata for {model_path}: {e}")
            return False
    return changed


def sync_enabled() -> bool:
    try:
        from modules import shared
        from scripts.models_info_helpers.config import KEY_SYNC_FORGE_METADATA
        return bool(shared.opts.data.get(KEY_SYNC_FORGE_METADATA, True))
    except Exception:
        return True
