import asyncio
import logging
import os
import threading
from typing import List, Callable, Optional, Dict, Any
from dataclasses import dataclass
from urllib.parse import urlparse
from datetime import datetime
import json
import io

from .api_client import ServiceName, ApiClient
from .model_dirs import as_directory_list, walk_model_files, root_for, singular, extensions_for
from .catalog import LORA_CATEGORIES, match_lora_category
from .metadata import keep_manual_fields, NO_PREVIEW_KEY
from .file_ops import preview_candidates
from . import forge_sync, header_meta
from .config import (
    KEY_CONCURRENT_REQUESTS, KEY_NSFW_FILTER,
    KEY_PREVIEW_WIDTH, KEY_AUTO_SORT_LORA, KEY_HEADER_FALLBACK, EXTENSION_VERSION,
    DEFAULT_CONCURRENT_REQUESTS, DEFAULT_NSFW_FILTER,
    DEFAULT_PREVIEW_WIDTH
)

logger = logging.getLogger("model-companion")

try:
    from modules import shared
except ImportError:
    shared = None

@dataclass
class ScanResult:
    filepath: str
    filename: str
    status: str       # "found", "not_found", "error", "skipped", "cached"
    source: str       # "civitai", "local", ""
    base_model: str
    message: str

class ScannerOrchestrator:
    """Orchestrates the full scan pipeline: enumerate → hash → query → save."""

    MAX_PREVIEW_ATTEMPTS = 8  # total download attempts (images x size variants)
    CANDIDATES_PER_ROUND = 2  # per image per round: given URL + untransformed URL

    def __init__(self, hash_engine, api_client: ApiClient, metadata_manager, file_operations):
        self.hash_engine = hash_engine
        self.api_client = api_client
        self.metadata_mgr = metadata_manager
        self.file_ops = file_operations
        self._cancel_event = threading.Event()
        self._active_thread: Optional[threading.Thread] = None

    def cancel(self):
        self._cancel_event.set()

    def is_running(self) -> bool:
        return self._active_thread is not None and self._active_thread.is_alive()

    def start_scan(self, directory: str, model_type: str,
                   base_model_filter: List[str],
                   scan_missing_only: bool,
                   progress_callback: Callable[[int, int, str], None],
                   completion_callback: Callable[[List[ScanResult]], None]):
        """Launch scan in a background thread (owns its own asyncio event loop)."""
        if self.is_running():
            logger.warning("Scan already in progress")
            return

        self._cancel_event.clear()
        self._active_thread = threading.Thread(
            target=self._run_scan_thread,
            args=(directory, model_type, base_model_filter,
                  scan_missing_only, progress_callback, completion_callback),
            daemon=True
        )
        self._active_thread.start()

    def _run_scan_thread(self, directory, model_type, base_model_filter,
                          scan_missing_only, progress_callback, completion_callback):
        """Background thread entry point — creates its own asyncio loop."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            results = loop.run_until_complete(
                self._scan_pipeline(directory, model_type, base_model_filter,
                                     scan_missing_only, progress_callback)
            )
            completion_callback(results)
        except Exception as e:
            logger.error(f"Scan failed: {e}", exc_info=True)
            completion_callback([ScanResult("", "", "error", "", "", str(e))])
        finally:
            loop.run_until_complete(self.api_client.close())
            loop.close()

    def _now_iso(self) -> str:
        return datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')

    def _run_sorting_logic(self, filepath: str, model_type: str, metadata: Any, directory: str) -> str:
        """Helper to run category-based LoRA sorting logic."""
        if model_type != "LoRA":
            return filepath

        auto_sort = False
        if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
            auto_sort = shared.opts.data.get(KEY_AUTO_SORT_LORA, False)

        if not auto_sort:
            return filepath

        if isinstance(metadata, dict):
            tags = metadata.get("tags")
        else:
            tags = getattr(metadata, "tags", None)

        if not tags:
            filename = os.path.basename(filepath)
            logger.debug(f"LoRA '{filename}' has no tags metadata, keeping at root")
            return filepath

        # Already filed into a category folder (by us or by hand): leave it there.
        parent = os.path.basename(os.path.dirname(os.path.abspath(filepath)))
        if parent in LORA_CATEGORIES and            os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(filepath)))) ==            os.path.normcase(os.path.abspath(directory)):
            return filepath

        match = match_lora_category(tags)
        matched_category, matched_tag = match if match else (None, None)

        if matched_category:
            expected_subfolder = os.path.join(directory, matched_category)
            if os.path.dirname(os.path.abspath(filepath)) == os.path.abspath(expected_subfolder):
                return filepath

            filename = os.path.basename(filepath)
            logger.debug(f"Auto-sorting LoRA '{filename}' (matched tag: '{matched_tag}') to '{matched_category}'")
            return self.file_ops.sort_into_subfolder(filepath, matched_category, directory, metadata)
        else:
            filename = os.path.basename(filepath)
            logger.debug(f"LoRA '{filename}' tags {tags} have no category matches, keeping at root")
            return filepath

    async def _scan_pipeline(self, directory, model_type, base_model_filter,
                               scan_missing_only, progress_callback) -> List[ScanResult]:
        """Core async pipeline."""
        model_type_singular = singular(model_type)

        # Step 1: Enumerate model files across every configured root
        roots = as_directory_list(directory)
        model_files = walk_model_files(roots, extensions_for(model_type))

        total = len(model_files)
        logger.info(f"Scan started for {total} {model_type_singular}")

        if total == 0:
            return []

        logger.info(f"Model Companion v{EXTENSION_VERSION}")

        max_concurrent = DEFAULT_CONCURRENT_REQUESTS
        if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
            max_concurrent = int(shared.opts.data.get(KEY_CONCURRENT_REQUESTS, DEFAULT_CONCURRENT_REQUESTS))
            
        semaphore = asyncio.Semaphore(max_concurrent)
        hash_semaphore = asyncio.Semaphore(1)

        # Monotonic, thread-safe counter variables for progress updates
        completed_count = 0
        completed_lock = asyncio.Lock()

        async def process_model(index: int, filepath: str):
            nonlocal completed_count
            if self._cancel_event.is_set():
                return ScanResult(filepath, os.path.basename(filepath),
                                  "skipped", "", "", "Cancelled")

            filename = os.path.basename(filepath)

            # Smart check: skip already scanned models instantly to make rescans subsecond.
            # Only skip if BOTH metadata AND a local preview image already exist.
            if self.metadata_mgr.has_metadata(filepath):
                existing = self.metadata_mgr.read(filepath) or {}
                preview_local = existing.get("previewLocalPath", "")
                preview_exists = bool(
                    existing.get(NO_PREVIEW_KEY)   # "no preview" counts as done
                    or (preview_local and
                        os.path.exists(os.path.join(os.path.dirname(filepath), preview_local)))
                    or preview_candidates(filepath)
                )
                if existing.get("model_id") and existing.get("baseModel") and preview_exists:
                    logger.info(f"Skipping {model_type_singular}: {filename}")
                    
                    # Run category-based LoRA sorting logic even if cached
                    final_filepath = filepath
                    file_root = root_for(filepath, roots) or roots[0]
                    if model_type == "LoRA":
                        loop = asyncio.get_running_loop()
                        final_filepath = await loop.run_in_executor(
                            None, self._run_sorting_logic, filepath, model_type, existing, file_root
                        )
                    # Keep Forge's <model>.json in step even for already-scanned models
                    self._sync_forge(final_filepath, existing, model_type)

                    async with completed_lock:
                        completed_count += 1
                        progress_callback(completed_count, total, f"Cached: {filename}")
                    return ScanResult(final_filepath, os.path.basename(final_filepath), "cached",
                                      existing.get("source", ""), existing.get("baseModel", ""),
                                      "Already has metadata")
                elif existing.get("model_id") and existing.get("baseModel"):
                    logger.debug(f"Metadata exists but no preview — will retry download: {filename}")

            # Step 2: Hash
            def hash_progress(bytes_read, total_bytes):
                pct = bytes_read / total_bytes
                progress_callback(completed_count, total, f"Hashing {filename}... {pct:.0%}")

            logger.info(f"Hashing {model_type_singular}: {filename}")
            try:
                # Retrieve configured hash algorithm (forced standard SHA256 only)
                algo = "sha256"

                # Run CPU and disk-bound hashing sequentially to prevent disk thrashing
                loop = asyncio.get_running_loop()
                async with hash_semaphore:
                    sha256 = await loop.run_in_executor(
                        None, self.hash_engine.get_hash, filepath, hash_progress, algo,
                        model_type, roots
                    )
            except Exception as e:
                logger.error(f"Hash failed for {filename}: {e}")
                async with completed_lock:
                    completed_count += 1
                    progress_callback(completed_count, total, f"Error: {filename}")
                return ScanResult(filepath, filename, "error", "", "", f"Hash error: {e}")

            if self._cancel_event.is_set():
                return ScanResult(filepath, filename, "skipped", "", "", "Cancelled")

            # Step 3: API query
            async with semaphore:
                metadata = await self.api_client.lookup_by_hash(
                    sha256, filename, model_type_singular)

            if metadata is None:
                local_result = await self._classify_locally(filepath, filename, sha256, model_type)
                if local_result is not None:
                    async with completed_lock:
                        completed_count += 1
                        progress_callback(completed_count, total, f"Local: {filename}")
                    return local_result
                logger.info(f"{filename} not found on Civitai")
                async with completed_lock:
                    completed_count += 1
                    progress_callback(completed_count, total, f"Not Found: {filename}")
                return ScanResult(filepath, filename, "not_found", "", "",
                                  "Not found on Civitai")

            # Step 4: Apply base model filter
            if base_model_filter and "All" not in base_model_filter:
                match_filter = False
                metadata_base_lower = metadata.base_model.lower()
                for filter_item in base_model_filter:
                    filter_item_lower = filter_item.lower()
                    if filter_item_lower in metadata_base_lower or metadata_base_lower in filter_item_lower:
                        match_filter = True
                        break
                if not match_filter:
                    logger.info(f"Filtered: {filename}")
                    async with completed_lock:
                        completed_count += 1
                        progress_callback(completed_count, total, f"Filtered: {filename}")
                    return ScanResult(filepath, filename, "skipped",
                                      metadata.source, metadata.base_model,
                                      f"Filtered out (base: {metadata.base_model})")

            # Step 5: Save metadata sidecar
            existing_sidecar = self.metadata_mgr.read(filepath) or {}
            existing_sha256 = existing_sidecar.get("sha256", "")

            # Deduce sha256 if returned in metadata hashes dict, otherwise keep previous
            sidecar_sha256 = sha256 if algo == "sha256" else (existing_sha256 or (metadata.hashes or {}).get("SHA256", "").lower() or sha256)

            # Step 6: Download preview image (static format only).
            # Found online: Civitai text data wins over hand edits (manual
            # values are only kept for models Civitai does not know, see _classify_locally).
            # Previews are different: a model keeps exactly one preview, and an
            # existing one (set by hand, placed next to the model, or downloaded
            # earlier) is never replaced. Only a model without any gets one.
            # "No preview" chosen in the edit dialog: never download one.
            no_preview = bool(existing_sidecar.get(NO_PREVIEW_KEY))
            existing_previews = [] if no_preview else preview_candidates(filepath)
            if no_preview:
                preview_path = None
                logger.debug(f"{filename}: no preview wanted, skipping download")
            elif existing_previews:
                preview_path = existing_previews[0]
                logger.debug(f"{filename}: keeping existing preview {os.path.basename(preview_path)}")
            else:
                preview_path = await self._download_preview(
                    filepath, metadata.preview_images
                )
            if (not preview_path and not no_preview
                    and metadata.source == ServiceName.CIVITAI.value and metadata.version_id):
                # civitai.red gave nothing usable: try the images civitai.com serves.
                tried = {img.get("url") for img in (metadata.preview_images or [])}
                try:
                    async with semaphore:
                        com_images = await self.api_client.civitai_com_images(
                            metadata.version_id, sha256)
                except Exception as e:
                    com_images = []
                    logger.debug(f"civitai.com preview lookup failed: {e}")
                com_images = [img for img in com_images if img.get("url") not in tried]
                if not com_images:
                    logger.info(f"{filename}: civitai.com has no other preview images")
                else:
                    preview_path = await self._download_preview(filepath, com_images)
                    if preview_path:
                        logger.info(f"{filename}: preview downloaded from civitai.com")
            if not preview_path and not no_preview:
                logger.warning(f"{filename}: no preview available")

            sidecar_data = {
                "schema_version": 1,
                "sha256": sidecar_sha256,
                "source": metadata.source,
                "fetchedAt": self._now_iso(),
                "previewLocalPath": os.path.basename(preview_path) if preview_path else "",
                "model_id": metadata.model_id,
                "version_id": metadata.version_id,
                "versionName": metadata.version_name,
                "name": metadata.name,
                "baseModel": metadata.base_model,
                "type": metadata.model_type,
                "tags": metadata.tags,
                "trainedWords": metadata.trained_words,
                "externalUrl": metadata.external_url,
                "description": metadata.description,
                "hashes": metadata.hashes,
            }
            if no_preview:
                sidecar_data[NO_PREVIEW_KEY] = True

            self.metadata_mgr.write(filepath, sidecar_data)
            logger.info(f"Metadata saved for {model_type_singular}: {filename}")

            # Step 7: Auto-sort LoRA by category if enabled and matches predefined tags
            final_filepath = filepath
            file_root = root_for(filepath, roots) or roots[0]
            if model_type == "LoRA":
                loop = asyncio.get_running_loop()
                final_filepath = await loop.run_in_executor(
                    None, self._run_sorting_logic, filepath, model_type, metadata, file_root
                )

            # Step 8: Feed Forge's own user metadata (activation text, sd version, ...)
            self._sync_forge(final_filepath, sidecar_data, model_type)
            
            async with completed_lock:
                completed_count += 1
                progress_callback(completed_count, total, f"Done: {filename}")

            saved_base = sidecar_data.get("baseModel") or metadata.base_model
            return ScanResult(final_filepath, os.path.basename(final_filepath), "found",
                               metadata.source, saved_base,
                               f"{saved_base} via {metadata.source}")

        # Run all models concurrently (bounded by semaphore)
        tasks = [process_model(i, fp) for i, fp in enumerate(model_files)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Convert exceptions to error results
        final_results = []
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"Scanner pipeline error: {r}", exc_info=True)
                final_results.append(ScanResult("", "", "error", "", "", str(r)))
            else:
                final_results.append(r)

        found = sum(1 for r in final_results if r.status == "found")
        cached = sum(1 for r in final_results if r.status == "cached")
        not_found = sum(1 for r in final_results if r.status == "not_found")
        errors = sum(1 for r in final_results if r.status == "error")
        return final_results

    def _sync_forge(self, filepath: str, sidecar: dict, model_type: str) -> None:
        """Write Forge's <model>.json keys from our sidecar (merge, never clobber)."""
        try:
            if forge_sync.sync_enabled() and isinstance(sidecar, dict):
                if forge_sync.sync_user_metadata(filepath, sidecar, model_type):
                    logger.debug(f"Forge user metadata synced: {os.path.basename(filepath)}")
        except Exception as e:
            logger.warning(f"Forge metadata sync failed for {os.path.basename(filepath)}: {e}")

    async def _classify_locally(self, filepath: str, filename: str, sha256: str,
                                model_type: str) -> Optional[ScanResult]:
        """Label a model from its safetensors header when no service knows it."""
        enabled = True
        if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
            enabled = bool(shared.opts.data.get(KEY_HEADER_FALLBACK, True))
        if not enabled:
            return None
        loop = asyncio.get_running_loop()
        label, extras = await loop.run_in_executor(None, header_meta.classify_file, filepath)
        if not label:
            return None

        existing = self.metadata_mgr.read(filepath) or {}
        if existing.get("linkedFromUrl") and existing.get("model_id"):
            # Linked by hand to a model page (edit dialog URL): that beats a guess.
            base = existing.get("baseModel") or label
            logger.info(f"{filename}: not found by hash, keeping info linked from "
                        f"{existing.get('externalUrl', 'the source URL')}")
            return ScanResult(filepath, filename, "found", existing.get("source", ""), base,
                              f"{base} (linked via source URL)")
        sidecar_data = {
            **existing,
            "schema_version": 1,
            "sha256": sha256,
            "source": "local",
            "fetchedAt": self._now_iso(),
            "previewLocalPath": existing.get("previewLocalPath", "") or next(
                (os.path.basename(p) for p in preview_candidates(filepath)), ""),
            "model_id": existing.get("model_id", ""),
            "version_id": existing.get("version_id", ""),
            "versionName": existing.get("versionName", ""),
            "name": existing.get("name") or os.path.splitext(filename)[0],
            "baseModel": label,
            "type": singular(model_type),
            "tags": existing.get("tags", []),
            "trainedWords": existing.get("trainedWords", []),
            "externalUrl": existing.get("externalUrl", ""),
            "description": existing.get("description", ""),
            "hashes": existing.get("hashes", {}),
            "header": extras,
        }
        keep_manual_fields(sidecar_data, existing)
        label = sidecar_data.get("baseModel") or label
        self.metadata_mgr.write(filepath, sidecar_data)
        self._sync_forge(filepath, sidecar_data, model_type)
        logger.info(f"{filename}: not online, classified from file header as {label}")
        return ScanResult(filepath, filename, "found", "local", label,
                          f"{label} (from file header, not found online)")

    async def _download_preview(self, filepath: str, preview_images: List[dict]) -> Optional[str]:
        """
        Download first non-animated preview image and save as JPEG.
        """
        from PIL import Image
        if not preview_images:
            return None

        # Filter out animated formats and NSFW if configured
        nsfw_filter = DEFAULT_NSFW_FILTER
        if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
            raw_filter = shared.opts.data.get(KEY_NSFW_FILTER, DEFAULT_NSFW_FILTER)
            # Extract first word, e.g. "None", "Soft", "Mature", "X"
            nsfw_filter = str(raw_filter).split()[0]

        static_images = []
        for img in preview_images:
            url = img.get("url", "")
            if not url:
                continue

            # 1. Skip if API metadata explicitly marks it as video/animated
            img_type = str(img.get("type", "image")).lower()
            if img_type in ("video", "animated"):
                logger.debug(f"Skipping animated preview (API marked type: {img_type})")
                continue

            # 2. Skip by URL extension check (video, gif, webm, etc.)
            parsed = urlparse(url)
            path_lower = parsed.path.lower()
            animated_exts = ('.gif', '.webm', '.mp4', '.m4v', '.mov', '.avi', '.ogg', '.ogv', '.hevc')
            if path_lower.endswith(animated_exts) or any(ext in path_lower for ext in ('.gif', '.webm', '.mp4')):
                logger.debug("Skipping animated preview by URL extension")
                continue

            # 3. Apply NSFW filter.
            # Civitai uses 'None' as the clean rating; empty/missing ratings pass too.
            # Only filter out explicit content based on user setting.
            nsfw = str(img.get("nsfw", "")).strip().lower()
            # Treat blank, 'none', 'safe' as always-safe regardless of filter level
            is_safe_rating = nsfw in ("", "none", "safe")
            if not is_safe_rating:
                if nsfw_filter == "None":
                    # Strict: block everything that isn't explicitly safe
                    continue
                if nsfw_filter == "Soft" and nsfw in ("mature", "x", "nsfw", "adult", "explicit"):
                    continue
                if nsfw_filter == "Mature" and nsfw in ("x", "explicit", "adult"):
                    continue

            static_images.append(img)

        if not static_images:
            return None

        # Try each suitable image in turn: a dead/404 first URL must not cost us
        # the preview when the source offered several.
        dest_path = os.path.splitext(filepath)[0] + ".preview.jpg"
        # Breadth-first: try the best variant of every image before falling back
        # to smaller variants. A media object that is missing from the CDN is
        # missing in *all* its variants, so trying the next image first finds a
        # live preview far sooner than exhausting one dead image's sizes.
        candidate_lists = []
        for img in static_images:
            urls = [u for u in ([img.get("url", "")] + list(img.get("fallback_urls") or [])) if u]
            if urls:
                candidate_lists.append(urls)
        if not candidate_lists:
            return None

        # Both URLs of an image are tried before moving to the next one: the first
        # image is the model's showcase art, so it is worth two requests.
        attempts = 0
        depth = max(len(urls) for urls in candidate_lists)
        for round_start in range(0, depth, self.CANDIDATES_PER_ROUND):
            for urls in candidate_lists:
                for url in urls[round_start:round_start + self.CANDIDATES_PER_ROUND]:
                    if attempts >= self.MAX_PREVIEW_ATTEMPTS:
                        logger.debug(f"Preview attempt cap ({self.MAX_PREVIEW_ATTEMPTS}) reached")
                        return None
                    attempts += 1
                    result = await self._try_download_preview_url(url, dest_path)
                    if result:
                        if attempts > 1:
                            logger.info(f"Preview downloaded on attempt {attempts} "
                                        f"({os.path.basename(filepath)}) from {url}")
                        return result
        logger.debug(f"No preview could be downloaded after {attempts} attempt(s)")
        return None

    async def _try_download_preview_url(self, url: str, dest_path: str) -> Optional[str]:
        """Download one preview URL to dest_path. Returns the path or None."""
        from PIL import Image
        if not url:
            return None

        try:
            await self.api_client._ensure_session()
            async with self.api_client.session.get(url) as resp:
                if resp.status != 200:
                    logger.warning(f"Failed to download preview: HTTP {resp.status} - {url}")
                    return None

                # Read body
                data = await resp.read()
                
                # Check Content-Type header to prevent downloading animated formats if mislabeled
                content_type = resp.headers.get("Content-Type", "").lower()
                if any(anim_type in content_type for anim_type in ("image/gif", "video/webm", "video/mp4")):
                    logger.debug("Skipping animated preview by Content-Type header")
                    return None

                # Convert to PIL Image
                image = Image.open(io.BytesIO(data))
                
                # Double check frame count for formats like webp/png/apng which can contain animations
                if getattr(image, "is_animated", False) or (getattr(image, "n_frames", 1) > 1):
                    logger.debug("Skipping animated multi-frame preview")
                    return None

                # Resize image if configured (with default fallback width)
                width = DEFAULT_PREVIEW_WIDTH
                if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
                    width = shared.opts.data.get(KEY_PREVIEW_WIDTH, DEFAULT_PREVIEW_WIDTH)

                # Downscale while preserving aspect ratio if not 'original'
                if width != "original":
                    try:
                        width_int = int(width)
                        image.thumbnail((width_int, width_int), Image.Resampling.LANCZOS)
                    except Exception:
                        pass
                
                # Flatten alpha transparency onto white RGB for JPEG compatibility
                if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
                    background = Image.new("RGB", image.size, (255, 255, 255))
                    background.paste(image, mask=image.split()[3] if image.mode == "RGBA" else None)
                    image = background
                elif image.mode != "RGB":
                    image = image.convert("RGB")

                # Save image as JPEG
                image.save(dest_path, "JPEG", quality=90)
                return dest_path

        except Exception as e:
            logger.error(f"Error downloading preview ({url}): {e}")
            if os.path.exists(dest_path):
                try:
                    os.remove(dest_path)
                except Exception:
                    pass
            return None
