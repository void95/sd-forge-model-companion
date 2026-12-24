"""Model directory enumeration that mirrors Forge Neo's own behaviour.

Forge Neo supports plural directory overrides (``--lora-dirs``, ``--ckpt-dirs``)
and lists models from *all* of them (see ``sd_forge_lora.networks.process_network_files``
and ``modules.sd_models.list_models``).  Previously the extension only looked at
the first directory, so models living in additional roots were invisible to the
scanner, the update checker and the subfolder organizer.
"""
import os
from typing import Iterable, List, Optional

MODEL_EXTENSIONS = ('.safetensors', '.ckpt', '.pt', '.bin')
# Forge Neo loads .ckpt / .safetensors / .gguf checkpoints (sd_models.list_models).
CHECKPOINT_EXTENSIONS = MODEL_EXTENSIONS + ('.gguf',)
VAE_EXTENSIONS = ('.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.sft', '.gguf')

# Every model category the extension manages.  Keys are the API/UI identifiers.
#   singular  - label used in logs and stored as sidecar "type" for local files
#   tab_ids   - substrings of the Extra Networks element ids (e.g. txt2img_lora_controls)
#   civitai   - Civitai ModelType values that belong to this category
MODEL_TYPES = {
    "Checkpoints": {"singular": "Checkpoint", "tab_ids": ["checkpoints"],
                    "civitai": ["Checkpoint"], "extensions": CHECKPOINT_EXTENSIONS},
    "LoRA": {"singular": "LoRA", "tab_ids": ["lora"],
             "civitai": ["LORA", "LoCon", "DoRA"], "extensions": MODEL_EXTENSIONS},
    "VAE": {"singular": "VAE", "tab_ids": ["vae"],
            "civitai": ["VAE"], "extensions": VAE_EXTENSIONS},
    "Embeddings": {"singular": "Embedding", "tab_ids": ["textual_inversion", "embedding"],
                   "civitai": ["TextualInversion"], "extensions": MODEL_EXTENSIONS},
}


def normalize_model_type(value) -> str:
    """Map loose spellings ("lora", "Checkpoint", "textual_inversion", ...) to a key."""
    v = str(value or "").strip().lower()
    for key, info in MODEL_TYPES.items():
        if v in (key.lower(), info["singular"].lower()) or v in info["tab_ids"]:
            return key
        if any(c.lower() == v for c in info["civitai"]):
            return key
    if "checkpoint" in v:
        return "Checkpoints"
    if "lora" in v or "locon" in v or "dora" in v:
        return "LoRA"
    if "vae" in v:
        return "VAE"
    if "embedding" in v or "inversion" in v:
        return "Embeddings"
    return ""


def singular(model_type: str) -> str:
    info = MODEL_TYPES.get(normalize_model_type(model_type))
    return info["singular"] if info else str(model_type)


def extensions_for(model_type: str):
    info = MODEL_TYPES.get(normalize_model_type(model_type))
    return info["extensions"] if info else MODEL_EXTENSIONS


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.realpath(path)))


def _dedupe(paths: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for p in paths:
        if not p:
            continue
        key = _norm(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(os.path.abspath(p))
    return out


def resolve_model_directories(model_type: str) -> List[str]:
    """Return every root directory Forge itself would list for this model type.

    The first entry is the primary directory (the one used for new subfolders
    when a file's root cannot be determined), matching the old single-directory
    behaviour for backwards compatibility.
    """
    try:
        from modules import paths, shared
        models_path = paths.models_path
        co = getattr(shared, "cmd_opts", None)
    except Exception:
        models_path, co = "./models", None

    model_type = normalize_model_type(model_type) or model_type
    dirs: List[str] = []
    if model_type == "Checkpoints":
        if co is not None:
            if getattr(co, "ckpt_dir", None):
                dirs.append(co.ckpt_dir)
            for value in getattr(co, "ckpt_dirs", None) or []:
                dirs.append(value)
        try:
            from modules import sd_models
            if getattr(sd_models, "model_path", None):
                dirs.append(sd_models.model_path)
        except Exception:
            pass
        dirs.append(os.path.join(models_path, "Stable-diffusion"))
    elif model_type == "VAE":
        if co is not None:
            if getattr(co, "vae_dir", None):
                dirs.append(co.vae_dir)
            for value in getattr(co, "vae_dirs", None) or []:
                dirs.append(value)
        try:
            from modules import sd_vae
            if getattr(sd_vae, "vae_path", None):
                dirs.append(sd_vae.vae_path)
        except Exception:
            pass
        dirs.append(os.path.join(models_path, "VAE"))
    elif model_type == "Embeddings":
        if co is not None and getattr(co, "embeddings_dir", None):
            dirs.append(co.embeddings_dir)
        dirs.append(os.path.join(models_path, "embeddings"))
        try:  # A1111 kept embeddings next to webui.py
            from modules import paths as _paths
            legacy = os.path.join(_paths.script_path, "embeddings")
            if os.path.isdir(legacy):
                dirs.append(legacy)
        except Exception:
            pass
    else:
        if co is not None:
            if getattr(co, "lora_dir", None):
                dirs.append(co.lora_dir)
            for value in getattr(co, "lora_dirs", None) or []:
                dirs.append(value)
        dirs.append(os.path.join(models_path, "Lora"))

    return _dedupe(dirs)


def as_directory_list(directory) -> List[str]:
    """Accept a single path or a list of paths and always return a list."""
    if directory is None:
        return []
    if isinstance(directory, (list, tuple, set)):
        return [d for d in directory if d]
    return [directory]


def walk_model_files(directories, extensions=None) -> List[str]:
    """Enumerate model files across all roots, deduplicated (roots may overlap)."""
    extensions = tuple(extensions or MODEL_EXTENSIONS)
    seen, files = set(), []
    for directory in as_directory_list(directories):
        if not os.path.isdir(directory):
            continue
        for root, _, names in os.walk(directory):
            for f in names:
                if f.lower().endswith(extensions):
                    path = os.path.join(root, f)
                    key = _norm(path)
                    if key not in seen:
                        seen.add(key)
                        files.append(path)
    return files


def root_for(filepath: str, directories) -> Optional[str]:
    """Return the configured root that contains ``filepath`` (deepest match wins)."""
    target = _norm(filepath)
    best, best_len = None, -1
    for directory in as_directory_list(directories):
        root = _norm(directory)
        if (target.startswith(root + os.sep) or target == root) and len(root) > best_len:
            best, best_len = directory, len(root)
    return best


def is_inside(filepath: str, directories) -> bool:
    return root_for(filepath, directories) is not None


def model_type_for_path(filepath: str) -> str:
    """Category whose configured roots contain ``filepath`` (deepest root wins)."""
    best, best_len = "", -1
    for key in MODEL_TYPES:
        root = root_for(filepath, resolve_model_directories(key))
        if root is not None and len(_norm(root)) > best_len:
            best, best_len = key, len(_norm(root))
    return best
