import os
import json
import logging
import tempfile
from typing import Optional, Any

logger = logging.getLogger("model-companion")

def sanitize_base_model(base_model: Optional[str]) -> str:
    """Consolidated sanitization utility for model architecture names."""
    if not base_model:
        return "Unknown"
    base_model_str = str(base_model).strip()
    if "noobai" in base_model_str.lower():
        return "NoobAI"
    return base_model_str

# Sidecar key listing the fields the user set by hand in the edit dialog.
# For models no service knows, scans keep those fields instead of replacing
# them with the file-header guess. Models found online take the online data.
MANUAL_FIELDS_KEY = "manualFields"

# Sidecar flag set by "No preview" in the edit dialog: scans never download a
# preview for this model (until the user picks an image again).
NO_PREVIEW_KEY = "noPreview"


def keep_manual_fields(new_data: dict, existing: Optional[dict]) -> dict:
    """Copy every hand-edited field from ``existing`` into ``new_data``."""
    existing = existing or {}
    manual = [k for k in (existing.get(MANUAL_FIELDS_KEY) or []) if isinstance(k, str)]
    for key in manual:
        if key in existing:
            new_data[key] = existing[key]
    if manual:
        new_data[MANUAL_FIELDS_KEY] = manual
    return new_data


class MetadataManager:
    SIDECAR_SUFFIX = ".metadata"
    SCHEMA_VERSION = 1

    def get_sidecar_path(self, model_path: str) -> str:
        base_no_ext, _ = os.path.splitext(model_path)
        return base_no_ext + self.SIDECAR_SUFFIX

    def has_metadata(self, model_path: str) -> bool:
        sidecar_path = self.get_sidecar_path(model_path)
        return os.path.exists(sidecar_path)

    def read(self, model_path: str) -> Optional[dict]:
        """Read flat metadata sidecar directly without legacy fallbacks."""
        sidecar_path = self.get_sidecar_path(model_path)
        if os.path.exists(sidecar_path):
            try:
                with open(sidecar_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        data["schema_version"] = self.SCHEMA_VERSION
                        if "baseModel" in data:
                            data["baseModel"] = sanitize_base_model(data["baseModel"])
                        return data
            except Exception as e:
                logger.error(f"Error reading sidecar {sidecar_path}: {e}")
        return None

    def write(self, model_path: str, data: dict) -> None:
        """Write metadata sidecar atomically (write-to-temp + rename)."""
        sidecar_path = self.get_sidecar_path(model_path)
        
        dir_name = os.path.dirname(sidecar_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            
        fd, temp_path = tempfile.mkstemp(dir=dir_name or ".", suffix=".tmp")
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            os.replace(temp_path, sidecar_path)
        except Exception as e:
            logger.error(f"Error writing sidecar atomically to {sidecar_path}: {e}")
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
            raise e

    def update_field(self, model_path: str, key: str, value: Any) -> None:
        """Update a single field directly at the root level of the flat sidecar file."""
        data = self.read(model_path) or {
            "schema_version": self.SCHEMA_VERSION,
            "sha256": "",
            "source": "custom",
            "fetchedAt": ""
        }
        data[key] = value
        self.write(model_path, data)
