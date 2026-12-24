import hashlib
import json
import logging
import os
import tempfile
from typing import List, Optional

logger = logging.getLogger("model-companion")


class HashEngine:
    """SHA-256 provider with two cache layers.

    1. The extension's own ``.metadata`` sidecar (travels with the file when the
       extension moves/renames it).  Entries record file size + mtime so a model
       replaced in place is re-hashed instead of keeping a stale digest.
    2. Forge's ``cache.json`` "hashes" table, using the *same titles Forge uses*
       (``checkpoint/<relative name with ext>`` and ``lora/<basename>``) so hashes
       are shared both ways: a checkpoint Forge already hashed is free for us,
       and one we hash is free for Forge when it is next loaded.

    Forge keeps LoRA *AddNet* hashes in a separate ``hashes-addnet`` table; those
    are not full-file SHA-256 and are never mixed with this cache.
    """

    CHUNK_SIZE = 1024 * 1024 * 8  # 8MB chunks for progress reporting

    def get_hash(self, filepath: str, progress_callback=None, algo: str = "sha256",
                 model_type: Optional[str] = None, roots: Optional[List[str]] = None) -> str:
        cached, replaced = self._check_cache(filepath)
        if cached:
            return cached

        titles = self.forge_titles(filepath, model_type, roots)
        # If our sidecar proves the file was replaced in place, do not trust
        # Forge's mtime-only cache entry either (same-second replacements).
        forge_hash = None if replaced else self._read_forge_cache(filepath, titles)
        if forge_hash:
            self._save_cache(filepath, forge_hash)
            return forge_hash

        hash_hex = self._calculate_sha256(filepath, progress_callback)
        self._save_cache(filepath, hash_hex)
        self._write_forge_cache(filepath, titles, hash_hex)
        return hash_hex

    # ------------------------------------------------------------------ Forge
    @staticmethod
    def forge_titles(filepath: str, model_type: Optional[str], roots: Optional[List[str]]) -> List[str]:
        """Cache titles Forge would use for this file (see sd_models / networks)."""
        titles: List[str] = []
        mt = (model_type or "").lower()
        if "checkpoint" in mt:
            abspath = os.path.abspath(filepath)
            for root in roots or []:
                root_abs = os.path.abspath(root)
                if abspath.startswith(root_abs):
                    rel = abspath[len(root_abs):].strip("/").strip("\\")
                    if rel:
                        titles.append(f"checkpoint/{rel}")
            titles.append(f"checkpoint/{os.path.basename(filepath)}")
        elif "lora" in mt:
            titles.append(f"lora/{os.path.splitext(os.path.basename(filepath))[0]}")
        elif "embedding" in mt or "inversion" in mt:
            # modules/textual_inversion: hashes.sha256(path, "textual_inversion/" + name)
            titles.append(f"textual_inversion/{os.path.splitext(os.path.basename(filepath))[0]}")
        return titles

    @staticmethod
    def _read_forge_cache(filepath: str, titles: List[str]) -> Optional[str]:
        if not titles:
            return None
        try:
            from modules import hashes
        except Exception:
            return None
        for title in titles:
            try:
                val = hashes.sha256_from_cache(filepath, title)
            except Exception:
                val = None
            if val and len(val) == 64:
                return val.lower()
        return None

    @staticmethod
    def _write_forge_cache(filepath: str, titles: List[str], hash_hex: str) -> None:
        if not titles:
            return
        try:
            from modules import hashes
            table = hashes.cache("hashes")
            mtime = os.path.getmtime(filepath)
            table[titles[0]] = {"mtime": mtime, "sha256": hash_hex}  # canonical title only
            hashes.dump_cache()
        except Exception as e:
            logger.debug(f"Could not update Forge hash cache: {e}")

    # ---------------------------------------------------------------- hashing
    def _calculate_sha256(self, filepath: str, progress_callback=None) -> str:
        file_size = os.path.getsize(filepath)
        sha256 = hashlib.sha256()
        bytes_read = 0
        with open(filepath, 'rb') as f:
            while True:
                chunk = f.read(self.CHUNK_SIZE)
                if not chunk:
                    break
                sha256.update(chunk)
                bytes_read += len(chunk)
                if progress_callback:
                    try:
                        progress_callback(bytes_read, file_size)
                    except Exception as e:
                        logger.warning(f"SHA256 progress callback failed: {e}")
        return sha256.hexdigest().lower()

    # ---------------------------------------------------------------- sidecar
    @staticmethod
    def _sidecar_path(filepath: str) -> str:
        base_no_ext, _ = os.path.splitext(filepath)
        return base_no_ext + ".metadata"

    def _check_cache(self, filepath: str):
        """Return (sha256 or None, replaced_in_place) from the sidecar."""
        metadata_path = self._sidecar_path(filepath)
        if not os.path.exists(metadata_path):
            return None, False
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            return None, False
        val = (data.get("sha256") or "").strip().lower()
        if len(val) != 64:
            return None, False
        # Invalidate when the model was replaced in place (size/mtime recorded).
        try:
            st = os.stat(filepath)
            rec_size, rec_mtime = data.get("file_size"), data.get("file_mtime")
            if rec_size is not None and int(rec_size) != st.st_size:
                return None, True
            if rec_mtime is not None and float(rec_mtime) < st.st_mtime - 1.0:
                return None, True
        except Exception:
            pass
        return val, False

    def _save_cache(self, filepath: str, hash_hex: str) -> None:
        """Merge the hash into the sidecar without discarding other fields."""
        metadata_path = self._sidecar_path(filepath)
        data = {}
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        data.setdefault("schema_version", 1)
        data["sha256"] = hash_hex
        try:
            st = os.stat(filepath)
            data["file_size"] = st.st_size
            data["file_mtime"] = st.st_mtime
        except Exception:
            pass

        dir_name = os.path.dirname(metadata_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
        try:
            fd, temp_path = tempfile.mkstemp(dir=dir_name or ".", suffix=".tmp")
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            os.replace(temp_path, metadata_path)
        except Exception as e:
            logger.warning(f"Failed to save SHA256 to metadata sidecar for {filepath}: {e}")
