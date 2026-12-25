import asyncio
import logging
import os
import threading
from typing import List, Callable, Optional
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .api_client import ServiceName, ApiClient
from .config import (
    KEY_CONCURRENT_REQUESTS,
    DEFAULT_CONCURRENT_REQUESTS,
)

logger = logging.getLogger("model-companion")

try:
    from modules import shared
except ImportError:
    shared = None


@dataclass
class UpdateInfo:
    filepath: str
    filename: str
    name: str
    source: str
    current_version_id: int
    current_version_name: str
    latest_version_id: int
    latest_version_name: str
    latest_published_at: str
    update_available: bool
    external_url: str
    status: str   # "update", "current", "not_found", "skipped", "error"
    message: str
    base_model: str = ""


class UpdateChecker:
    """
    Orchestrates a "check for new versions" pass over a model directory.

    Unlike ScannerOrchestrator this performs NO hashing: it reads the metadata
    sidecars that Scan already wrote (model_id + version_id + source) and asks
    each source for the newest published version of that model. That makes it
    far cheaper than a scan (one network call per model, no disk-bound hashing).

    It deliberately owns a *fresh* ApiClient per run (created inside the worker
    thread/event loop). The module-level ApiClient is shared between the two
    scanners and is bound to whichever event loop touches it first; reusing it
    here would let a finishing scan close the session out from under an
    in-flight update check (and vice-versa). A per-run client sidesteps that
    entirely and lets an update check run alongside a scan safely.
    """

    def __init__(self, metadata_manager):
        self.metadata_mgr = metadata_manager
        self._cancel_event = threading.Event()
        self._active_thread: Optional[threading.Thread] = None

    def cancel(self):
        self._cancel_event.set()

    def is_running(self) -> bool:
        return self._active_thread is not None and self._active_thread.is_alive()

    def start_check(self, directory: str, model_type: str,
                    progress_callback: Callable[[int, int, str], None],
                    completion_callback: Callable[[List[UpdateInfo]], None]):
        if self.is_running():
            logger.warning("Update check already in progress")
            return

        self._cancel_event.clear()
        self._active_thread = threading.Thread(
            target=self._run_thread,
            args=(directory, model_type, progress_callback, completion_callback),
            daemon=True
        )
        self._active_thread.start()

    def _run_thread(self, directory, model_type, progress_callback, completion_callback):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        api_client = ApiClient()  # own client; see class docstring
        try:
            results = loop.run_until_complete(
                self._pipeline(api_client, directory, model_type, progress_callback)
            )
            completion_callback(results)
        except Exception as e:
            logger.error(f"Update check failed: {e}", exc_info=True)
            completion_callback([UpdateInfo("", "", "", "", 0, "", 0, "", "",
                                            False, "", "error", str(e))])
        finally:
            try:
                loop.run_until_complete(api_client.close())
            except Exception:
                pass
            loop.close()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    async def _pipeline(self, api_client: ApiClient, directory, model_type,
                        progress_callback) -> List[UpdateInfo]:
        from .model_dirs import walk_model_files, singular, extensions_for
        model_type_singular = singular(model_type)
        model_files = walk_model_files(directory, extensions_for(model_type))  # str or list of roots

        total = len(model_files)
        logger.info(f"Update check started for {total} {model_type_singular}")
        if total == 0:
            return []

        # Pre-read every sidecar once. This lets us avoid re-reading inside each
        # per-model task AND build a map of versions already installed locally,
        # so a newest version you already have as a separate file is not flagged
        # as an "update".
        sidecars = {}
        owned_versions = {}  # (source, str(model_id)) -> set(version_id:int)
        for fp in model_files:
            m = self.metadata_mgr.read(fp)
            sidecars[fp] = m
            if not m:
                continue
            mid = m.get("model_id")
            vid = m.get("version_id")
            src = str(m.get("source", "")).strip().lower()
            if not mid or not vid or not src:
                continue
            try:
                vid = int(vid)
            except (TypeError, ValueError):
                continue
            owned_versions.setdefault((src, str(mid)), set()).add(vid)

        max_concurrent = DEFAULT_CONCURRENT_REQUESTS
        if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
            try:
                max_concurrent = int(shared.opts.data.get(KEY_CONCURRENT_REQUESTS, DEFAULT_CONCURRENT_REQUESTS))
            except Exception:
                max_concurrent = DEFAULT_CONCURRENT_REQUESTS

        semaphore = asyncio.Semaphore(max(1, max_concurrent))
        completed = 0
        completed_lock = asyncio.Lock()

        async def bump(message: str):
            nonlocal completed
            async with completed_lock:
                completed += 1
                progress_callback(completed, total, message)

        async def process(filepath: str) -> UpdateInfo:
            filename = os.path.basename(filepath)

            if self._cancel_event.is_set():
                return UpdateInfo(filepath, filename, filename, "", 0, "", 0, "", "",
                                  False, "", "skipped", "Cancelled")

            meta = sidecars.get(filepath)
            if not meta or not meta.get("model_id"):
                await bump(f"No metadata: {filename}")
                return UpdateInfo(filepath, filename, filename, "", 0, "", 0, "", "",
                                  False, "", "skipped", "No metadata - run Scan first")

            source_str = str(meta.get("source", "")).strip().lower()
            try:
                source = ServiceName(source_str)
            except ValueError:
                await bump(f"Unknown source: {filename}")
                return UpdateInfo(filepath, filename, meta.get("name", filename),
                                  source_str, 0, "", 0, "", "", False,
                                  meta.get("externalUrl", ""), "skipped",
                                  "Custom/unknown source - cannot check")

            current_vid = meta.get("version_id") or 0
            try:
                current_vid = int(current_vid)
            except (TypeError, ValueError):
                current_vid = 0
            if not current_vid:
                await bump(f"No version id: {filename}")
                return UpdateInfo(filepath, filename, meta.get("name", filename),
                                  source_str, 0, meta.get("versionName", ""), 0, "", "",
                                  False, meta.get("externalUrl", ""), "skipped",
                                  "No stored version id - rescan to enable update checks")

            try:
                async with semaphore:
                    latest = await api_client.get_latest_version(
                        meta.get("model_id"), source,
                        current_version_id=current_vid,
                        current_version_name=meta.get("versionName", ""),
                        current_base_model=meta.get("baseModel", ""),
                        sha256=str(meta.get("sha256") or ""),
                        model_type=model_type)
            except Exception as e:
                logger.error(f"Update check error for {filename}: {e}")
                await bump(f"Error: {filename}")
                return UpdateInfo(filepath, filename, meta.get("name", filename),
                                  source_str, current_vid, meta.get("versionName", ""),
                                  0, "", "", False, meta.get("externalUrl", ""),
                                  "error", str(e))

            if latest is None:
                await bump(f"Not found: {filename}")
                return UpdateInfo(filepath, filename, meta.get("name", filename),
                                  source_str, current_vid, meta.get("versionName", ""),
                                  0, "", "", False, meta.get("externalUrl", ""),
                                  "not_found", "Model no longer found on source")

            # An ignored version stays hidden only while it is still the newest one.
            # If a version newer than the ignored id appears, it shows again.
            ignored_vid = meta.get("ignoredVersionId") or 0
            try:
                ignored_vid = int(ignored_vid)
            except (TypeError, ValueError):
                ignored_vid = 0

            is_newer = bool(latest.version_id) and latest.version_id != current_vid

            # If the newest version is already installed locally as another file
            # (same model + source), there is nothing to update to.
            owned = owned_versions.get((source_str, str(meta.get("model_id"))), set())
            already_owned = latest.version_id in owned

            update_available = (is_newer
                                and latest.version_id != ignored_vid
                                and not already_owned)

            # Persist the result back into the existing sidecar in a single
            # atomic write (reuses MetadataManager.write).
            try:
                meta["latestVersionId"] = latest.version_id
                meta["latestVersionName"] = latest.version_name
                meta["updateAvailable"] = update_available
                # Leftovers of the removed "new variants" feature.
                meta.pop("newVariants", None)
                meta.pop("ignoredVariantIds", None)
                meta["latestVersionUrl"] = latest.external_url
                meta["lastCheckedAt"] = self._now_iso()
                self.metadata_mgr.write(filepath, meta)
            except Exception as e:
                logger.warning(f"Failed to persist update info for {filename}: {e}")

            status = "update" if update_available else "current"
            if update_available:
                msg = f"Update: {meta.get('versionName', '?')} \u2192 {latest.version_name}"
            elif is_newer and already_owned:
                msg = f"Newest version ({latest.version_name}) already installed locally"
            elif is_newer and latest.version_id == ignored_vid:
                status = "ignored"
                msg = f"Ignored version {latest.version_name}"
            else:
                msg = "Up to date"
            await bump(f"{'Update available' if update_available else 'Current'}: {filename}")
            return UpdateInfo(
                filepath, filename, meta.get("name", filename), source_str,
                current_vid, meta.get("versionName", ""),
                latest.version_id, latest.version_name, latest.published_at,
                update_available, latest.external_url or meta.get("externalUrl", ""),
                status, msg, base_model=meta.get("baseModel", "")
            )

        tasks = [process(fp) for fp in model_files]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        final: List[UpdateInfo] = []
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"Update pipeline error: {r}", exc_info=True)
                final.append(UpdateInfo("", "", "", "", 0, "", 0, "", "",
                                        False, "", "error", str(r)))
            else:
                final.append(r)

        updates = sum(1 for r in final if r.status == "update")
        logger.info(f"Update check complete: {updates} update(s) available")
        return final
