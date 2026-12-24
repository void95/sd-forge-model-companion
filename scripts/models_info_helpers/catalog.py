"""Catalogues of model categories: base models, model types, LoRA sort categories.

Civitai publishes its current enums at ``GET /api/v1/enums`` (no key required):
``BaseModel``, ``ActiveBaseModel``, ``ModelType``, ``ModelFileType`` and
``BaseModelType``.  The extension fetches that list live (cached for a day) so
new architectures show up without an extension update; the lists below are the
offline fallback, kept in step with the enums at the time of writing.
"""
import json
import logging
import threading
import time
import urllib.request
from typing import Dict, List, Optional

from .config import CIVITAI_BASE_URL

logger = logging.getLogger("model-companion")

CIVITAI_ENUMS_URL = f"{CIVITAI_BASE_URL}/enums"
CACHE_TTL_SECONDS = 24 * 60 * 60

FALLBACK_BASE_MODELS: List[str] = [
    "Anima", "AuraFlow", "Chroma", "CogVideoX", "Ernie",
    "Flux.1 S", "Flux.1 D", "Flux.1 Krea", "Flux.1 Kontext",
    "Flux.2 D", "Flux.2 Klein 9B", "Flux.2 Klein 9B-base", "Flux.2 Klein 4B", "Flux.2 Klein 4B-base",
    "Flux.3", "Flux.3 Klein", "Flux.3 Klein-base", "Flux 3 Video",
    "MOSS Image", "Fibo 2.0", "Grok", "HappyHorse", "HiDream", "HiDream-O1",
    "Hunyuan 1", "Hunyuan Video", "Ideogram 4.0", "Ideogram 4.5", "Boogu", "Illustrious",
    "Imagen4", "Kolors", "Krea 2", "Krea 2 Turbo", "Krea 3",
    "LTXV", "LTXV2", "LTXV 2.3", "LTXV 2.5", "Lens", "Lumina", "MageFlow", "MAI", "Mochi",
    "Nano Banana", "NoobAI", "ODOR", "OpenAI", "Upscaler", "Other", "PixArt a", "PixArt E",
    "Playground v2", "Pony", "Pony V7", "Qwen", "Qwen 2", "Qwen 2.1", "Qwen 3", "Stable Cascade",
    "SD 1.4", "SD 1.5", "SD 1.5 LCM", "SD 1.5 Hyper", "SD 2.0", "SD 2.0 768", "SD 2.1",
    "SD 2.1 768", "SD 2.1 Unclip", "SD 3", "SD 3.5", "SD 3.5 Large", "SD 3.5 Large Turbo",
    "SD 3.5 Medium", "SDXL 0.9", "SDXL 1.0", "SDXL 1.0 LCM", "SDXL Lightning", "SDXL Hyper",
    "SDXL Turbo", "SDXL Distilled", "Reve", "Muse Image", "Seedream", "SVD", "SVD XT", "Sora 2",
    "Veo 3", "Gemini Omni", "Wan Video", "Wan Video 1.3B t2v", "Wan Video 14B t2v",
    "Wan Video 14B i2v 480p", "Wan Video 14B i2v 720p", "Wan Video 2.2 TI2V-5B",
    "Wan Video 2.2 I2V-A14B", "Wan Video 2.2 T2V-A14B", "Wan Video 2.5 T2V", "Wan Video 2.5 I2V",
    "Wan Image 2.7", "Wan Video 2.7", "Wan Video 3.0", "ZImageTurbo", "ZImageBase",
    "Ming Image Design 0.1", "Ming Image Design Layer 0.1", "Vidu Q1", "MiniMax H3",
    "MiniMax H3 Image", "Kling", "Seedance", "Hailuo by MiniMax", "ACE Audio", "MiniMax Music 3",
    "YuE2", "Sonilo", "PolyGen", "Tripo", "Hunyuan3D", "Pixal3D", "Trellis.2",
]

FALLBACK_MODEL_TYPES: List[str] = [
    "Checkpoint", "TextualInversion", "Hypernetwork", "AestheticGradient", "LORA", "LoCon",
    "DoRA", "Controlnet", "Upscaler", "MotionModule", "VAE", "TextEncoder", "UNet",
    "CLIPVision", "Poses", "Wildcards", "Workflows", "ComfyWorkflows", "Detection",
    "VisionLanguage", "CLIP", "LLM", "Other",
]

# Civitai's model category tags -> LoRA subfolder name.  Every category Civitai
# currently offers gets its own folder; matching is exact first, then substring.
LORA_CATEGORIES: Dict[str, List[str]] = {
    "Character": ["character"],
    "Celebrity": ["celebrity"],
    "Style": ["style"],
    "Concept": ["concept"],
    "Clothing": ["clothing", "fashion"],
    "Pose": ["poses", "pose"],
    "Action": ["action"],
    "Background": ["background", "environment"],
    "Buildings": ["buildings", "architecture"],
    "Vehicle": ["vehicle"],
    "Objects": ["objects"],
    "Animal": ["animal"],
    "Assets": ["assets"],
    "Utility": ["tool", "utility"],
}

_lock = threading.Lock()
_cache: Dict[str, object] = {"data": None, "fetched": 0.0}


def fetch_civitai_enums(force: bool = False, timeout: float = 10.0) -> Optional[dict]:
    """Return Civitai's enum lists (cached), or None if unreachable."""
    with _lock:
        data = _cache["data"]
        if data is not None and not force and time.time() - float(_cache["fetched"]) < CACHE_TTL_SECONDS:
            return data
    try:
        req = urllib.request.Request(CIVITAI_ENUMS_URL, headers={"User-Agent": "sd-forge-model-companion"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            loaded = json.loads(resp.read().decode("utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("unexpected response shape")
    except Exception as e:
        logger.warning(f"Could not fetch Civitai categories ({e}); using built-in list")
        with _lock:
            return _cache["data"]  # stale data beats the fallback
    with _lock:
        _cache["data"] = loaded
        _cache["fetched"] = time.time()
    return loaded


def _merge(*lists) -> List[str]:
    seen, out = set(), []
    for lst in lists:
        for item in lst or []:
            name = str(item).strip()
            if name and name.lower() not in seen:
                seen.add(name.lower())
                out.append(name)
    return out


def base_models(force: bool = False, local: Optional[List[str]] = None) -> dict:
    enums = fetch_civitai_enums(force)
    live = (enums or {}).get("BaseModel") or []
    active = (enums or {}).get("ActiveBaseModel") or []
    return {
        "base_models": _merge(live, FALLBACK_BASE_MODELS, local),
        "active_base_models": list(active),
        "source": "civitai" if live else "builtin",
    }


def model_types(force: bool = False) -> dict:
    enums = fetch_civitai_enums(force)
    live = (enums or {}).get("ModelType") or []
    return {
        "model_types": _merge(live, FALLBACK_MODEL_TYPES),
        "file_types": list((enums or {}).get("ModelFileType") or []),
        "base_model_types": list((enums or {}).get("BaseModelType") or []),
        "source": "civitai" if live else "builtin",
    }


def match_lora_category(tags) -> Optional[tuple]:
    """Return (category, tag) for the first tag that names a category."""
    clean = [str(t).strip().lower() for t in (tags or []) if str(t).strip()]
    for tag in clean:  # exact pass
        for category, needles in LORA_CATEGORIES.items():
            if tag in needles:
                return category, tag
    for tag in clean:  # substring pass (e.g. "anime style")
        for category, needles in LORA_CATEGORIES.items():
            if any(n in tag for n in needles):
                return category, tag
    return None
