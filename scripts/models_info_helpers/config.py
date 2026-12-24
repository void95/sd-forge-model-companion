import os

EXTENSION_VERSION = "1.0.0"

# Extension keys and defaults
KEY_CIVITAI_API_KEY = "models_info_civitai_api_key"
KEY_PREVIEW_WIDTH = "models_info_preview_width"
KEY_AUTO_SORT_LORA = "models_info_auto_sort_lora"
KEY_NSFW_FILTER = "models_info_nsfw_filter"
KEY_CONCURRENT_REQUESTS = "models_info_concurrent_requests"
KEY_SYNC_FORGE_METADATA = "models_info_sync_forge_metadata"
KEY_HEADER_FALLBACK = "models_info_header_fallback"
KEY_HIDE_NATIVE_BUTTONS = "models_info_hide_native_buttons"
KEY_BULK_HASH_LOOKUP = "models_info_bulk_hash_lookup"
KEY_SHOW_BTN_OPEN = "models_info_show_btn_open"
KEY_SHOW_BTN_TRIGGER = "models_info_show_btn_trigger"
KEY_SHOW_BTN_INFO = "models_info_show_btn_info"
KEY_SHOW_BTN_EDIT = "models_info_show_btn_edit"
KEY_SHOW_BTN_RENAME = "models_info_show_btn_rename"
KEY_SHOW_BTN_DELETE = "models_info_show_btn_delete"

DEFAULT_PREVIEW_WIDTH = "512"
DEFAULT_CONCURRENT_REQUESTS = 3
DEFAULT_NSFW_FILTER = "Soft (Hide explicit/adult content)"

# API Endpoints
CIVITAI_DOMAIN = "civitai.red"  # used for the API and for every model link
CIVITAI_BASE_URL = f"https://{CIVITAI_DOMAIN}/api/v1"
CIVITAI_FALLBACK_BASE_URL = "https://civitai.com/api/v1"  # asked when civitai.red has nothing

