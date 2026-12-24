import os
import re
import logging
import queue
import json
import threading
from typing import List, Tuple, Dict, Any, Optional

import gradio as gr
from fastapi import FastAPI, APIRouter, Request, HTTPException, Form, File, UploadFile
from fastapi.responses import JSONResponse

# Defensive imports for AUTOMATIC1111 modules
try:
    from modules import script_callbacks, shared, sd_models, paths
except ImportError:
    script_callbacks = None
    shared = None
    sd_models = None
    paths = None

from scripts.models_info_helpers.config import (
    KEY_CIVITAI_API_KEY,
    KEY_PREVIEW_WIDTH, KEY_AUTO_SORT_LORA,
    KEY_NSFW_FILTER, KEY_CONCURRENT_REQUESTS,
    KEY_SYNC_FORGE_METADATA, KEY_HEADER_FALLBACK, KEY_HIDE_NATIVE_BUTTONS,
    CIVITAI_DOMAIN, KEY_BULK_HASH_LOOKUP,
    KEY_SHOW_BTN_OPEN, KEY_SHOW_BTN_TRIGGER, KEY_SHOW_BTN_INFO, KEY_SHOW_BTN_EDIT,
    KEY_SHOW_BTN_RENAME, KEY_SHOW_BTN_DELETE,
    DEFAULT_PREVIEW_WIDTH, DEFAULT_CONCURRENT_REQUESTS,
    DEFAULT_NSFW_FILTER
)
from scripts.models_info_helpers.model_dirs import (
    MODEL_TYPES, resolve_model_directories, walk_model_files, is_inside,
    extensions_for, model_type_for_path, normalize_model_type
)
from scripts.models_info_helpers import catalog
from scripts.models_info_helpers import forge_sync
from scripts.models_info_helpers.hash_engine import HashEngine
from scripts.models_info_helpers.api_client import ApiClient, ServiceName
from scripts.models_info_helpers.metadata import MetadataManager, sanitize_base_model, MANUAL_FIELDS_KEY, NO_PREVIEW_KEY
from scripts.models_info_helpers.file_ops import FileOperations, remove_other_previews, preview_candidates
from scripts.models_info_helpers.scanner import ScannerOrchestrator, ScanResult
from scripts.models_info_helpers.version_check import UpdateChecker, UpdateInfo

def sanitize_settings():
    if shared is not None and hasattr(shared, 'opts') and hasattr(shared.opts, 'data'):
        # Sanitize concurrent requests
        val = shared.opts.data.get(KEY_CONCURRENT_REQUESTS)
        if val is not None and not isinstance(val, int):
            try:
                shared.opts.data[KEY_CONCURRENT_REQUESTS] = int(float(val))
            except Exception:
                shared.opts.data[KEY_CONCURRENT_REQUESTS] = DEFAULT_CONCURRENT_REQUESTS

        # Sanitize preview width (could be "original" or numeric string/int)
        width_val = shared.opts.data.get(KEY_PREVIEW_WIDTH)
        if width_val is not None:
            if width_val != "original" and width_val not in ("256", "512", "1024", "2048"):
                try:
                    parsed_w = str(int(float(width_val)))
                    if parsed_w in ("256", "512", "1024", "2048"):
                        shared.opts.data[KEY_PREVIEW_WIDTH] = parsed_w
                    else:
                        shared.opts.data[KEY_PREVIEW_WIDTH] = DEFAULT_PREVIEW_WIDTH
                except Exception:
                    shared.opts.data[KEY_PREVIEW_WIDTH] = DEFAULT_PREVIEW_WIDTH

sanitize_settings()

logger = logging.getLogger("model-companion")

class ColoredFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[1;36m",    # Cyan
        logging.INFO: "\033[1;32m",     # Green
        logging.WARNING: "\033[1;33m",  # Yellow
        logging.ERROR: "\033[1;31m",    # Red
        logging.CRITICAL: "\033[1;41m", # Red background
    }
    RESET = "\033[0m"

    def format(self, record):
        color = self.COLORS.get(record.levelno, "")
        header = "\033[1;36m[Model Companion]\033[0m"
        level = f"{color}{record.levelname}{self.RESET}"
        msg = record.getMessage()
        return f"{header} {level}: {msg}"

if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(ColoredFormatter())
    logger.addHandler(console_handler)
    logger.propagate = False

logger.setLevel(logging.INFO)


# Initialize shared engines
hash_engine = HashEngine()
api_client = ApiClient()
metadata_mgr = MetadataManager()
file_ops = FileOperations()

# Fully isolated scanners, one per model category (Checkpoints, LoRA, VAE, Embeddings)
scanners = {
    m_type: ScannerOrchestrator(hash_engine, api_client, metadata_mgr, file_ops)
    for m_type in MODEL_TYPES
}

class ScanState:
    def __init__(self):
        self.lock = threading.Lock()
        self.is_running = False
        self.scanned_count = 0
        self.total_count = 0
        self.progress_message = "Idle"
        self.results: List[ScanResult] = []
        self.log_messages: List[str] = []

# Fully isolated scan states
active_scan_states = {m_type: ScanState() for m_type in MODEL_TYPES}

# Update checkers + states (mirror the scanner layout; each type is isolated).
update_checkers = {m_type: UpdateChecker(metadata_mgr) for m_type in MODEL_TYPES}
active_update_states = {m_type: ScanState() for m_type in MODEL_TYPES}

INVALID_TYPE = "Invalid model type. Must be one of: " + ", ".join(MODEL_TYPES)


def resolve_type(value) -> str:
    """Accept "lora", "Checkpoint", "textual_inversion", ... ; raise 400 otherwise."""
    m_type = normalize_model_type(value)
    if m_type not in MODEL_TYPES:
        raise HTTPException(status_code=400, detail=INVALID_TYPE)
    return m_type

def make_progress_callback(model_type: str):
    state = active_scan_states[model_type]
    def cb(current: int, total: int, message: str):
        with state.lock:
            state.scanned_count = current
            state.total_count = total
            state.progress_message = message
            
            log_line = f"[{current}/{total}] {message}"
            if log_line not in state.log_messages:
                state.log_messages.append(log_line)
                if len(state.log_messages) > 100:
                    state.log_messages.pop(0)
    return cb

def make_completion_callback(model_type: str):
    state = active_scan_states[model_type]
    def cb(results: List[ScanResult]):
        with state.lock:
            state.is_running = False
            state.results = results
            
            found = sum(1 for r in results if r.status == "found")
            cached = sum(1 for r in results if r.status == "cached")
            not_found = sum(1 for r in results if r.status == "not_found")
            errors = sum(1 for r in results if r.status == "error")
            
            summary = f"Scan complete: {found} found, {cached} cached, {not_found} not found, {errors} errors."
            state.log_messages.append(summary)
            state.progress_message = "Scan Complete"
    return cb

def make_update_progress_callback(model_type: str):
    state = active_update_states[model_type]
    def cb(current: int, total: int, message: str):
        with state.lock:
            state.scanned_count = current
            state.total_count = total
            state.progress_message = message
            log_line = f"[{current}/{total}] {message}"
            if log_line not in state.log_messages:
                state.log_messages.append(log_line)
                if len(state.log_messages) > 100:
                    state.log_messages.pop(0)
    return cb

def make_update_completion_callback(model_type: str):
    state = active_update_states[model_type]
    def cb(results):
        with state.lock:
            state.is_running = False
            state.results = results
            updates = sum(1 for r in results if r.status == "update")
            current = sum(1 for r in results if r.status == "current")
            skipped = sum(1 for r in results if r.status == "skipped")
            errors = sum(1 for r in results if r.status in ("error", "not_found"))
            state.log_messages.append(
                f"Update check complete: {updates} update(s), {current} up to date, "
                f"{skipped} skipped, {errors} errors/not-found."
            )
            state.progress_message = (f"{updates} update(s) available"
                                      if updates else "All up to date")
    return cb

def resolve_model_directory(model_type: str) -> str:
    """Primary directory for the model type (first of resolve_model_directories)."""
    dirs = resolve_model_directories(model_type)
    fallback = {"Checkpoints": "Stable-diffusion", "LoRA": "Lora", "VAE": "VAE", "Embeddings": "embeddings"}
    return dirs[0] if dirs else os.path.join("models", fallback.get(model_type, model_type))

def handle_scan(model_type: str, base_model_filter: List[str], scan_missing_only: bool):
    """Trigger background scanning under strict functional isolation."""
    scanner = scanners.get(model_type)
    state = active_scan_states.get(model_type)
    if not scanner or not state:
        return "Invalid model type."
        
    if scanner.is_running():
        return "A scan is already in progress for this type."
        
    directories = resolve_model_directories(model_type)
    if not os.path.exists(directories[0]):
        os.makedirs(directories[0], exist_ok=True)

    state.is_running = True
    state.scanned_count = 0
    state.total_count = 0
    state.progress_message = f"Scanning {model_type} directory..."
    state.log_messages = [f"Starting scan in {', '.join(directories)}..."]
    state.results = []
    
    scanner.start_scan(
        directory=directories,
        model_type=model_type,
        base_model_filter=base_model_filter,
        scan_missing_only=scan_missing_only,
        progress_callback=make_progress_callback(model_type),
        completion_callback=make_completion_callback(model_type)
    )
    return "Scan started."

def handle_cancel(model_type: str):
    scanner = scanners.get(model_type)
    state = active_scan_states.get(model_type)
    if not scanner or not state:
        return "Invalid model type."
        
    if not scanner.is_running():
        return "No scan in progress for this type."
        
    scanner.cancel()
    state.is_running = False
    state.progress_message = "Scan Cancelled"
    state.log_messages.append("Scan cancelled by user.")
    return "Scan cancellation requested."

def handle_check_updates(model_type: str):
    """Trigger a background 'check for new versions' pass for one model type."""
    checker = update_checkers.get(model_type)
    state = active_update_states.get(model_type)
    if not checker or not state:
        return "Invalid model type."

    if checker.is_running():
        return "An update check is already in progress for this type."

    directories = [d for d in resolve_model_directories(model_type) if os.path.exists(d)]
    if not directories:
        return "Model directory does not exist yet - run a Scan first."

    state.is_running = True
    state.scanned_count = 0
    state.total_count = 0
    state.progress_message = f"Checking {model_type} for updates..."
    state.log_messages = [f"Starting update check in {', '.join(directories)}..."]
    state.results = []

    checker.start_check(
        directory=directories,
        model_type=model_type,
        progress_callback=make_update_progress_callback(model_type),
        completion_callback=make_update_completion_callback(model_type)
    )
    return "Update check started."

def handle_cancel_updates(model_type: str):
    checker = update_checkers.get(model_type)
    state = active_update_states.get(model_type)
    if not checker or not state:
        return "Invalid model type."

    if not checker.is_running():
        return "No update check in progress for this type."

    checker.cancel()
    state.is_running = False
    state.progress_message = "Update Check Cancelled"
    state.log_messages.append("Update check cancelled by user.")
    return "Update check cancellation requested."

# ----------------- Gradio Callbacks -----------------

def on_ui_settings():
    section = ("models_info", "Model Companion")
    sanitize_settings()

    if shared is not None and hasattr(shared, 'opts'):
        shared.opts.add_option(KEY_CIVITAI_API_KEY, shared.OptionInfo(
            "", "Civitai API Key (optional: public models are found without one)",
            gr.Textbox, {"type": "password"},
            section=section
        ))
        shared.opts.add_option(KEY_BULK_HASH_LOOKUP, shared.OptionInfo(
            True, "Use Civitai's bulk hash lookup (one request per 100 models instead of one each)",
            section=section
        ))
        shared.opts.add_option(KEY_PREVIEW_WIDTH, shared.OptionInfo(
            DEFAULT_PREVIEW_WIDTH, "Preview Image Width",
            gr.Dropdown, {"choices": ["256", "512", "1024", "2048", "original"]},
            section=section
        ))
        shared.opts.add_option(KEY_AUTO_SORT_LORA, shared.OptionInfo(
            False, "Auto-sort LoRA into category subfolders",
            section=section
        ))
        shared.opts.add_option(KEY_NSFW_FILTER, shared.OptionInfo(
            DEFAULT_NSFW_FILTER, "Maximum NSFW level for preview images",
            gr.Dropdown, {"choices": [
                "None (Strict: block all mature content)",
                "Soft (Hide explicit/adult content)",
                "Mature (Hide extreme/X-rated content only)",
                "X (Allow all content)"
            ]},
            section=section
        ))
        shared.opts.add_option(KEY_CONCURRENT_REQUESTS, shared.OptionInfo(
            DEFAULT_CONCURRENT_REQUESTS, "Max concurrent API requests",
            gr.Slider, {"minimum": 1, "maximum": 10, "step": 1},
            section=section
        ))
        shared.opts.add_option(KEY_SYNC_FORGE_METADATA, shared.OptionInfo(
            True, "Write trigger words / base model into Forge's own <model>.json (card click & preset filter)",
            section=section
        ))
        shared.opts.add_option(KEY_HEADER_FALLBACK, shared.OptionInfo(
            True, "Classify models not found online from their safetensors header (self-trained LoRAs)",
            section=section
        ))
        shared.opts.add_option(KEY_HIDE_NATIVE_BUTTONS, shared.OptionInfo(
            False, "Hide the webui's built-in card buttons (copy path / show / edit metadata) on enhanced cards",
            section=section
        ))
        shared.opts.add_option(KEY_SHOW_BTN_OPEN, shared.OptionInfo(
            True, "Show the '🌐 Open source page' button on cards", section=section
        ))
        shared.opts.add_option(KEY_SHOW_BTN_TRIGGER, shared.OptionInfo(
            True, "Show the '🏷️ Inject trigger words' button on cards", section=section
        ))
        shared.opts.add_option(KEY_SHOW_BTN_INFO, shared.OptionInfo(
            True, "Show the 'ℹ️ Description & details' button on cards", section=section
        ))
        shared.opts.add_option(KEY_SHOW_BTN_EDIT, shared.OptionInfo(
            True, "Show the '⚙️ Edit metadata & preview' button on cards", section=section
        ))
        shared.opts.add_option(KEY_SHOW_BTN_RENAME, shared.OptionInfo(
            True, "Show the '✏️ Rename model' button on cards", section=section
        ))
        shared.opts.add_option(KEY_SHOW_BTN_DELETE, shared.OptionInfo(
            True, "Show the '🗑️ Delete model' button on cards", section=section
        ))

# Note: on_ui_tabs has been completely removed to avoid adding a top-level tab.

# ----------------- FastAPI Integration -----------------

_CIVITAI_HOST_RE = re.compile(r"^(https?://)(?:www\.)?civitai\.(?:com|green|red)(?=/|$)", re.IGNORECASE)


def to_civitai_red(url: str) -> str:
    """Point stored Civitai links (civitai.com / .green from older scans) at civitai.red."""
    return _CIVITAI_HOST_RE.sub(lambda m: m.group(1) + CIVITAI_DOMAIN, str(url))


def is_safe_filepath(filepath: str) -> bool:
    """Validate that the requested path resides strictly inside authorized model folders."""
    if not filepath:
        return False
    try:
        for m_type in MODEL_TYPES:
            if is_inside(filepath, resolve_model_directories(m_type)):
                return True
    except Exception:
        pass
    return False

def register_api(demo: Optional[Any], app: FastAPI):
    router = APIRouter(prefix="/models-info/api", tags=["models-info"])

    @router.get("/model-types")
    def api_model_types(refresh: bool = False):
        """Categories this extension manages + every model type Civitai knows."""
        data = catalog.model_types(force=refresh)
        data["supported"] = [
            {"id": key, "label": info["singular"], "civitai_types": info["civitai"],
             "directories": resolve_model_directories(key)}
            for key, info in MODEL_TYPES.items()
        ]
        return data

    @router.get("/categories")
    def api_categories():
        """LoRA sort categories (Civitai category tags -> subfolder)."""
        return {"categories": catalog.LORA_CATEGORIES}

    @router.get("/progress/{model_type}")
    async def get_progress(model_type: str):
        model_type = resolve_type(model_type)
        state = active_scan_states[model_type]
        with state.lock:
            return {
                "is_running": state.is_running,
                "scanned": state.scanned_count,
                "total": state.total_count,
                "percent": int((state.scanned_count / state.total_count * 100) if state.total_count > 0 else 0),
                "message": state.progress_message,
                "logs": list(state.log_messages),
                "results": [
                    {
                        "filepath": r.filepath,
                        "filename": r.filename,
                        "status": r.status,
                        "source": r.source,
                        "base_model": r.base_model,
                        "message": r.message
                    }
                    for r in state.results
                ]
            }

    @router.post("/scan")
    async def api_scan(request: Request):
        try:
            body = await request.json()
        except:
            body = {}
            
        model_type = resolve_type(body.get("model_type", "Checkpoints"))
        scan_missing_only = body.get("scan_missing_only", False)
        base_model_filter = body.get("base_model_filter", ["All"])
        
        status = handle_scan(model_type, base_model_filter, scan_missing_only)
        return {"status": "started", "detail": status}

    @router.post("/cancel")
    async def api_cancel(request: Request):
        try:
            body = await request.json()
        except:
            body = {}
        model_type = resolve_type(body.get("model_type", "Checkpoints"))
        status = handle_cancel(model_type)
        return {"status": "cancelled", "detail": status}

    @router.post("/check-updates")
    async def api_check_updates(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}

        model_type = resolve_type(body.get("model_type", "Checkpoints"))
        status = handle_check_updates(model_type)
        return {"status": "started", "detail": status}

    @router.post("/cancel-updates")
    async def api_cancel_updates(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        model_type = resolve_type(body.get("model_type", "Checkpoints"))
        status = handle_cancel_updates(model_type)
        return {"status": "cancelled", "detail": status}

    @router.get("/update-progress/{model_type}")
    async def get_update_progress(model_type: str):
        model_type = resolve_type(model_type)

        state = active_update_states[model_type]
        with state.lock:
            return {
                "is_running": state.is_running,
                "scanned": state.scanned_count,
                "total": state.total_count,
                "percent": int((state.scanned_count / state.total_count * 100) if state.total_count > 0 else 0),
                "message": state.progress_message,
                "logs": list(state.log_messages),
                "results": [
                    {
                        "filepath": r.filepath,
                        "filename": r.filename,
                        "name": r.name,
                        "source": r.source,
                        "current_version_id": r.current_version_id,
                        "current_version_name": r.current_version_name,
                        "latest_version_id": r.latest_version_id,
                        "latest_version_name": r.latest_version_name,
                        "latest_published_at": r.latest_published_at,
                        "update_available": r.update_available,
                        "external_url": r.external_url,
                        "status": r.status,
                        "message": r.message,
                        "base_model": getattr(r, "base_model", "")
                    }
                    for r in state.results
                ]
            }

    @router.post("/rename")
    def api_rename(body: dict):
        filepath = body.get("filepath")
        new_name = body.get("new_name")
        if not filepath or not new_name:
            raise HTTPException(status_code=400, detail="Missing filepath or new_name")
            
        if not is_safe_filepath(filepath):
            raise HTTPException(status_code=403, detail="Access denied: Path traversal attempt blocked")
            
        try:
            new_filepath = file_ops.rename_model(filepath, new_name)
            return {"status": "success", "new_filepath": new_filepath}
        except Exception as e:
            logger.error(f"API rename failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/delete")
    def api_delete(body: dict):
        filepath = body.get("filepath")
        if not filepath:
            raise HTTPException(status_code=400, detail="Missing filepath")
            
        if not is_safe_filepath(filepath):
            raise HTTPException(status_code=403, detail="Access denied: Path traversal attempt blocked")
            
        try:
            file_ops.delete_model(filepath)
            return {"status": "success"}
        except Exception as e:
            logger.error(f"API delete failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/ignore-update")
    def api_ignore_update(body: dict):
        filepath = body.get("filepath")
        version_id = body.get("version_id")
        if not filepath or version_id is None:
            raise HTTPException(status_code=400, detail="Missing filepath or version_id")

        if not is_safe_filepath(filepath):
            raise HTTPException(status_code=403, detail="Access denied: Path traversal attempt blocked")

        try:
            vid = int(version_id)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid version_id")

        meta = metadata_mgr.read(filepath)
        if not meta:
            raise HTTPException(status_code=404, detail="No metadata for this model - run Scan first")

        try:
            meta["ignoredVersionId"] = vid
            meta["updateAvailable"] = False
            metadata_mgr.write(filepath, meta)
            return {"status": "success", "ignoredVersionId": vid}
        except Exception as e:
            logger.error(f"API ignore-update failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/metadata-all")
    def api_metadata_all():
        """Loads the metadata sidecars of every managed category.

        Each entry carries ``modelCategory`` (Checkpoints / LoRA / VAE / Embeddings)
        so the frontend can fill each tab's base-model filter correctly.
        """
        meta_by_path = {}
        meta_by_filename = {}

        for m_type in MODEL_TYPES:
            for model_path in walk_model_files(resolve_model_directories(m_type), extensions_for(m_type)):
                sidecar_data = metadata_mgr.read(model_path)
                if sidecar_data:
                    sidecar_data["modelCategory"] = m_type
                    for key in ("externalUrl", "latestVersionUrl"):
                        if sidecar_data.get(key):
                            sidecar_data[key] = to_civitai_red(sidecar_data[key])
                    f = os.path.basename(model_path)
                    normalized_path = model_path.replace("\\", "/")
                    meta_by_path[normalized_path] = sidecar_data
                    meta_by_path[model_path] = sidecar_data
                    meta_by_filename[f] = sidecar_data

        return {
            "by_path": meta_by_path,
            "by_filename": meta_by_filename
        }

    @router.get("/base-models")
    def api_base_models(refresh: bool = False):
        """All base models: live from Civitai (cached 24h), built-in list as fallback,
        plus any custom base model already used in a local sidecar."""
        local = set()
        for m_type in MODEL_TYPES:
            for model_path in walk_model_files(resolve_model_directories(m_type), extensions_for(m_type)):
                meta = metadata_mgr.read(model_path) or {}
                base = str(meta.get("baseModel") or "").strip()
                if base and base.lower() != "unknown":
                    local.add(base)
        return catalog.base_models(force=refresh, local=sorted(local))

    @router.post("/edit-metadata")
    def api_edit_metadata(
        filepath: str = Form(...),
        base_model: str = Form(...),
        version_name: str = Form(...),
        preview_local_path: Optional[str] = Form(None),
        preview_file: Optional[UploadFile] = File(None),
        trained_words: Optional[str] = Form(None),
        external_url: Optional[str] = Form(None),
        remove_preview: Optional[str] = Form(None),
        preview_from_url: Optional[str] = Form(None)
    ):
        from datetime import datetime
        if not filepath:
            raise HTTPException(status_code=400, detail="Missing filepath")

        if not is_safe_filepath(filepath):
            raise HTTPException(status_code=403, detail="Access denied: Path traversal attempt blocked")

        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail=f"Model file not found: {filepath}")

        # 1. Update/Create Sidecar JSON
        sidecar_path = metadata_mgr.get_sidecar_path(filepath)
        raw_data = {}
        if os.path.exists(sidecar_path):
            try:
                with open(sidecar_path, 'r', encoding='utf-8') as f:
                    raw_data = json.load(f)
            except:
                pass

        words = [w.strip() for w in trained_words.split(",") if w.strip()] if trained_words else []

        # Remember which fields the user really changed: scans keep those values
        # instead of overwriting them with online data or file-header guesses.
        before = dict(raw_data)
        manual = list(raw_data.get(MANUAL_FIELDS_KEY) or [])

        changed_now = set()   # fields the user changed in this very save

        def mark(key, new_value, old_value):
            if new_value != old_value:
                changed_now.add(key)
                if key not in manual:
                    manual.append(key)

        new_base = sanitize_base_model(base_model)
        mark("baseModel", new_base, sanitize_base_model(before.get("baseModel")))
        new_version = version_name if version_name != "Unknown" else ""
        mark("versionName", new_version, before.get("versionName") or "")

        # Set values directly at the root of the flat dictionary (Schema Version 1)
        raw_data["schema_version"] = 1
        raw_data["baseModel"] = new_base
        raw_data["versionName"] = version_name

        if trained_words is not None:
            mark("trainedWords", words, list(before.get("trainedWords") or []))
            raw_data["trainedWords"] = words
        if external_url is not None:
            mark("externalUrl", to_civitai_red(external_url.strip()),
                 to_civitai_red(str(before.get("externalUrl") or "").strip()))
            raw_data["externalUrl"] = external_url
        if "name" not in raw_data:
            raw_data["name"] = os.path.splitext(os.path.basename(filepath))[0]
        if "source" not in raw_data:
            raw_data["source"] = "custom"
        if "fetchedAt" not in raw_data:
            raw_data["fetchedAt"] = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')

        # Always synchronize previewLocalPath with the actual preview file on disk if it exists
        base_no_ext, _ = os.path.splitext(filepath)
        for ext_val in (".preview.jpg", ".preview.png", ".png", ".jpg", ".jpeg"):
            if os.path.exists(base_no_ext + ext_val):
                raw_data["previewLocalPath"] = os.path.basename(base_no_ext + ext_val)
                break

        # 2. Local Preview Image Copying & Downscaling
        new_preview_path = ""
        preview_removed = False
        preview_warning = ""
        preview_image_source = None
        preview_is_file = False

        if preview_file and preview_file.filename:
            preview_image_source = preview_file
            preview_is_file = True
        elif preview_local_path:
            clean_preview_path = str(preview_local_path).strip().strip('"').strip("'")
            if clean_preview_path:
                if os.path.exists(clean_preview_path):
                    preview_image_source = clean_preview_path
                else:
                    raise HTTPException(status_code=400, detail=f"Local preview image not found: {clean_preview_path}")

        if preview_image_source:
            source = preview_image_source.file.read() if preview_is_file else preview_image_source
            new_preview_path = save_preview_image(filepath, source)
            raw_data["previewLocalPath"] = os.path.basename(new_preview_path)
            raw_data.pop(NO_PREVIEW_KEY, None)   # an own image lifts "no preview"
            if "previewLocalPath" not in manual:
                manual.append("previewLocalPath")
        elif str(remove_preview or "").lower() in ("1", "true", "yes", "on"):
            # "No preview": delete every preview file and never download one again.
            for path in preview_candidates(filepath):
                try:
                    os.remove(path)
                    logger.info(f"Removed preview {os.path.basename(path)} (no preview wanted)")
                except Exception as e:
                    raise HTTPException(status_code=500, detail=f"Could not delete {path}: {e}")
            raw_data["previewLocalPath"] = ""
            raw_data[NO_PREVIEW_KEY] = True
            if "previewLocalPath" not in manual:
                manual.append("previewLocalPath")
            preview_removed = True

        # "Load info & preview from this URL": take the metadata of the linked
        # Civitai page and its preview. Fields changed by hand in this same save
        # and a picked image / "No preview" win.
        if str(preview_from_url or "").lower() in ("1", "true", "yes", "on") \
                and (external_url or "").strip():
            want_preview = not (preview_image_source or preview_removed)
            info, fetched = load_from_url(filepath, external_url.strip(), want_preview)
            if info:
                online = {
                    "name": info.name,
                    "baseModel": info.base_model,
                    "versionName": info.version_name,
                    "type": info.model_type,
                    "tags": info.tags,
                    "trainedWords": info.trained_words,
                    "description": info.description,
                }
                for key, value in online.items():
                    if key in changed_now or value in (None, "", [], "Unknown"):
                        continue
                    raw_data[key] = value
                    if key in manual:          # now online data, not a hand edit
                        manual.remove(key)
                raw_data["model_id"] = info.model_id
                raw_data["version_id"] = info.version_id
                raw_data["source"] = info.source
                raw_data["hashes"] = info.hashes or raw_data.get("hashes") or {}
                raw_data["fetchedAt"] = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
                raw_data["linkedFromUrl"] = True
                for key in ("updateAvailable", "latestVersionId", "latestVersionName",
                            "latestVersionUrl", "ignoredVersionId"):
                    raw_data.pop(key, None)   # belonged to the previously linked model
            if fetched:
                new_preview_path = fetched
                raw_data["previewLocalPath"] = os.path.basename(fetched)
                raw_data.pop(NO_PREVIEW_KEY, None)
                if "previewLocalPath" not in manual:
                    manual.append("previewLocalPath")
            if not info and not fetched:
                preview_warning = ("Nothing could be loaded from that URL (not a "
                                   "Civitai model page or image link). The other changes "
                                   "were saved.")
            elif want_preview and not fetched:
                preview_warning = ("Info was loaded, but no usable preview image was found "
                                   "(no images, only videos, or all blocked by the NSFW "
                                   "filter). The old preview was kept.")

        try:
            if manual:
                raw_data[MANUAL_FIELDS_KEY] = manual
            metadata_mgr.write(filepath, raw_data)
        except Exception as e:
            logger.error(f"Failed to save edited metadata: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to save metadata: {e}")

        try:
            if forge_sync.sync_enabled():
                edit_type = (model_type_for_path(filepath)
                             or normalize_model_type(raw_data.get("type")) or "LoRA")
                forge_sync.sync_user_metadata(filepath, raw_data, edit_type)
        except Exception as e:
            logger.warning(f"Forge metadata sync after edit failed: {e}")

        # Tell the frontend which image to show right away (Forge's internal card
        # refresh button is not in the DOM, so the card would keep the old one).
        return {"status": "success", "preview_path": new_preview_path,
                "preview_removed": preview_removed, "preview_warning": preview_warning}

    app.include_router(router)


def load_from_url(filepath: str, url: str, want_preview: bool = True):
    """Read the model page at ``url``: returns (ModelMetadata or None, written
    preview path or ""). A direct image link only yields a preview.

    The preview is downloaded to a temporary folder first, so a failed attempt
    never touches the model's current preview."""
    import asyncio
    import shutil
    import tempfile

    async def run(tmp_model: str):
        client = ApiClient()
        try:
            info = await client.metadata_from_url(url)
            downloaded = ""
            if want_preview:
                images = (info.preview_images if info else
                          await client.preview_images_from_url(url))
                if images:
                    downloader = ScannerOrchestrator(None, client, None, None)
                    downloaded = await downloader._download_preview(tmp_model, images) or ""
            return info, downloaded
        finally:
            await client.close()

    tmp_dir = tempfile.mkdtemp(prefix="models-info-")
    try:
        loop = asyncio.new_event_loop()
        try:
            info, downloaded = loop.run_until_complete(
                run(os.path.join(tmp_dir, "model.safetensors")))
        finally:
            loop.close()
        preview = ""
        if downloaded and os.path.exists(downloaded):
            with open(downloaded, "rb") as f:
                preview = save_preview_image(filepath, f.read())
        if info:
            logger.info(f"Loaded '{info.name}' ({info.base_model}) from {url}")
        return info, preview
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"Loading from {url} failed: {e}")
        return None, ""
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def save_preview_image(filepath: str, source) -> str:
    """Save an image (bytes or a file path) as ``<model>.preview.jpg``, downscaled
    to the preview-width setting, and delete every other preview of the model.
    Returns the written path; raises HTTPException on bad input."""
    from PIL import Image
    import io

    try:
        image = Image.open(io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) \
            else Image.open(source)
        image.load()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Not a readable image: {e}")

    try:
        width = DEFAULT_PREVIEW_WIDTH
        if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
            width = shared.opts.data.get(KEY_PREVIEW_WIDTH, DEFAULT_PREVIEW_WIDTH)
        if width != "original":
            try:
                width_int = int(width)
                image.thumbnail((width_int, width_int), Image.Resampling.LANCZOS)
            except Exception:
                pass

        # Flatten alpha transparency onto white RGB for JPEG compatibility
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            image = image.convert("RGBA")
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            image = background
        elif image.mode != "RGB":
            image = image.convert("RGB")

        dest_path = os.path.splitext(filepath)[0] + ".preview.jpg"
        image.save(dest_path, "JPEG", quality=90)
    except Exception as e:
        logger.error(f"Failed to save preview image: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process preview image: {e}")

    # Exactly one preview per model: drop model.png, model.preview.png ...
    remove_other_previews(filepath, keep=dest_path)
    return dest_path

# ----------------- Extension Registration -----------------

if script_callbacks is not None:
    script_callbacks.on_ui_settings(on_ui_settings)
    # script_callbacks.on_ui_tabs has been removed.
    script_callbacks.on_app_started(register_api)
    # VAE cards: the extension does not add a tab of its own. Any Extra Networks
    # page whose id contains "vae" (e.g. sd-forge-vae-extranetwork) is enhanced
    # by the frontend; the scan/update API works with or without such a tab.
