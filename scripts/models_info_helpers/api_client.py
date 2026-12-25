import asyncio
import re
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Any
from enum import Enum
from .config import (CIVITAI_BASE_URL, CIVITAI_FALLBACK_BASE_URL, CIVITAI_DOMAIN,
                     KEY_CIVITAI_API_KEY, KEY_BULK_HASH_LOOKUP)
from .metadata import sanitize_base_model
from .model_dirs import MODEL_TYPES, normalize_model_type

logger = logging.getLogger("model-companion")

try:
    from modules import shared
except ImportError:
    shared = None

class ServiceName(Enum):
    CIVITAI = "civitai"

@dataclass
class ServiceConfig:
    name: ServiceName
    base_url: str
    hash_endpoint_template: str  # endpoint pattern for hash lookup
    model_detail_endpoint: str   # endpoint pattern for model detail (if needed)
    auth_header_key: str
    auth_header_value_template: str
    needs_detail_call: bool      # whether tags require a second API call

SERVICE_CONFIGS = {
    ServiceName.CIVITAI: ServiceConfig(
        name=ServiceName.CIVITAI,
        base_url=CIVITAI_BASE_URL,
        hash_endpoint_template="/model-versions/by-hash/{hash}",
        model_detail_endpoint="/models/{model_id}",
        auth_header_key="Authorization",
        auth_header_value_template="Bearer {key}",
        needs_detail_call=True,
    ),
}

@dataclass
class ModelMetadata:
    model_id: int
    version_id: int
    name: str
    base_model: str
    model_type: str
    tags: List[str]
    trained_words: List[str]
    external_url: str
    preview_images: List[dict]  # [{url, width, height, nsfw/rating, type}]
    description: str
    source: str
    version_name: str = ""
    hashes: dict = None
    file_metadata: dict = None
    raw_response: dict = None

@dataclass
class LatestVersion:
    """Newest published version of a model, used for update checks."""
    version_id: int
    version_name: str
    published_at: str
    external_url: str
    base_model: str = ""


BULK_BATCH_FAILED = object()  # sentinel: batch call failed, caller should use the single GET


class _CivitaiHashBatcher:
    """Coalesces concurrent by-hash lookups into POST /model-versions/by-hash.

    Civitai documents a bulk endpoint taking up to 100 full SHA256 hashes per
    request and returning the same objects as GET /model-versions/{id}. Scanning
    a library issues hundreds of lookups, so requests that arrive close together
    are gathered into one call. Hashes with no match are silently dropped by the
    API, which is reported back as a plain miss (None).
    """

    MAX_BATCH = 100
    WINDOW_SECONDS = 0.4

    def __init__(self, client: "ApiClient"):
        self.client = client
        self._pending = {}          # sha256 -> list[Future]
        self._flush_handle = None
        self._lock = asyncio.Lock()
        self.batches_sent = 0
        self.hashes_resolved = 0

    async def resolve(self, sha256: str):
        """Return the version object for this hash, None for a miss, or the
        BULK_BATCH_FAILED sentinel if the bulk call could not be made."""
        key = str(sha256).strip().lower()
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        async with self._lock:
            self._pending.setdefault(key, []).append(future)
            should_flush_now = len(self._pending) >= self.MAX_BATCH
            if not should_flush_now and self._flush_handle is None:
                self._flush_handle = asyncio.create_task(self._flush_after_window())

        if should_flush_now:
            await self._flush()
        return await future

    async def _flush_after_window(self):
        try:
            await asyncio.sleep(self.WINDOW_SECONDS)
            await self._flush()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug(f"Bulk flush task error: {e}")

    async def _flush(self):
        async with self._lock:
            if self._flush_handle is not None:
                self._flush_handle = None
            if not self._pending:
                return
            keys = list(self._pending.keys())[: self.MAX_BATCH]
            batch = {k: self._pending.pop(k) for k in keys}
            more_pending = bool(self._pending)

        try:
            results = await self.client.bulk_lookup_by_hashes(list(batch.keys()))
        except Exception as e:
            logger.warning(f"Civitai bulk hash lookup failed ({e}); using single lookups")
            results = None

        if results is None:
            payload = {k: BULK_BATCH_FAILED for k in batch}
        else:
            self.batches_sent += 1
            self.hashes_resolved += len(batch)
            payload = {k: results.get(k) for k in batch}

        for key, futures in batch.items():
            for future in futures:
                if not future.done():
                    future.set_result(payload[key])

        if more_pending:
            async with self._lock:
                if self._flush_handle is None and self._pending:
                    self._flush_handle = asyncio.create_task(self._flush_after_window())


class ApiClient:
    """Async HTTP client for Civitai (civitai.red, falling back to civitai.com)."""

    def __init__(self, mock_settings: Optional[dict] = None):
        self.session: Optional[Any] = None
        self.mock_settings = mock_settings or {}
        self._rate_limit_backoff = {
            ServiceName.CIVITAI: 0
        }

    async def _ensure_session(self):
        import aiohttp
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=30, connect=10)
            self.session = aiohttp.ClientSession(timeout=timeout)

    async def close(self):
        if self.session and not self.session.closed:
            await self.session.close()

    def _get_api_key(self, service: ServiceName) -> str:
        if shared is not None and hasattr(shared, 'opts') and shared.opts is not None:
            key = shared.opts.data.get(KEY_CIVITAI_API_KEY, "")
            if key:
                return key
        return self.mock_settings.get(KEY_CIVITAI_API_KEY, "")

    def _get_headers(self, service: ServiceName) -> dict:
        config = SERVICE_CONFIGS[service]
        key = self._get_api_key(service)
        if not key:
            return {}
        return {
            config.auth_header_key: config.auth_header_value_template.format(key=key)
        }

    async def _request_with_retry(self, service: ServiceName, url: str,
                                    max_retries: int = 3, method: str = "GET",
                                    json_body=None):
        """Request with backoff; a Civitai request that comes back empty on
        civitai.red is repeated once on civitai.com."""
        data = await self._request_once(service, url, max_retries, method, json_body)
        if (data is None and service == ServiceName.CIVITAI
                and url.startswith(CIVITAI_BASE_URL)):
            fallback_url = CIVITAI_FALLBACK_BASE_URL + url[len(CIVITAI_BASE_URL):]
            logger.debug("Civitai: nothing on civitai.red, trying civitai.com")
            data = await self._request_once(service, fallback_url, max_retries, method, json_body)
            if data is not None:
                logger.info("Civitai: found via civitai.com fallback")
        return data

    async def _request_once(self, service: ServiceName, url: str,
                            max_retries: int = 3, method: str = "GET",
                            json_body=None):
        """Execute a GET/POST request with exponential backoff on rate limits."""
        await self._ensure_session()
        headers = dict(self._get_headers(service) or {})
        if json_body is not None:
            headers.setdefault("Content-Type", "application/json")

        for attempt in range(max_retries):
            backoff = self._rate_limit_backoff[service]
            if backoff > 0:
                logger.info(f"Rate limit backoff: {backoff:.1f}s")
                await asyncio.sleep(backoff)
                self._rate_limit_backoff[service] = 0

            try:
                # API calls should not be logged to console
                request = (self.session.post(url, headers=headers, json=json_body)
                           if str(method).upper() == "POST"
                           else self.session.get(url, headers=headers))
                async with request as resp:
                    if resp.status == 200:
                        self._rate_limit_backoff[service] = 0
                        return await resp.json()

                    elif resp.status == 400 and json_body is not None:
                        body = (await resp.text())[:200]
                        logger.warning(f"{service.value} rejected the bulk request: {body}")
                        return None

                    elif resp.status == 404:
                        logger.debug(f"Not found on {service.value}")
                        return None

                    elif resp.status == 429:
                        retry_after = float(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
                        self._rate_limit_backoff[service] = retry_after
                        logger.warning(f"Rate limited by {service.value}, waiting {retry_after}s")
                        await asyncio.sleep(retry_after)
                        continue

                    elif resp.status == 401:
                        logger.error(f"Invalid API key for {service.value}")
                        return None

                    elif resp.status == 503:
                        # Maintenance / temporary outage: retry with backoff
                        # instead of failing the whole check immediately.
                        wait = float(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
                        logger.warning(f"{service.value} temporarily unavailable (503), retrying in {wait:.0f}s")
                        await asyncio.sleep(wait)
                        continue

                    else:
                        logger.warning(f"HTTP {resp.status} from {service.value}")
                        return None

            except asyncio.TimeoutError:
                logger.warning(f"Timeout querying {service.value} (attempt {attempt+1}/{max_retries})")
                await asyncio.sleep(2 ** attempt)
            except Exception as e:
                import aiohttp
                if isinstance(e, aiohttp.ClientError):
                    logger.error(f"Network error for {service.value}: {e}")
                else:
                    logger.error(f"Request error for {service.value}: {e}")
                await asyncio.sleep(2 ** attempt)

        logger.error(f"Exhausted retries for {service.value}")
        return None

    async def bulk_lookup_by_hashes(self, hashes: List[str]) -> Optional[dict]:
        """POST /model-versions/by-hash - up to 100 SHA256 hashes per call.

        Returns {sha256_lower: version_object} for the hashes that matched, or
        None if the request itself failed (so the caller can fall back). Hashes
        without a match are simply absent from the response.
        """
        valid = [h.strip().lower() for h in hashes if isinstance(h, str) and len(h.strip()) == 64]
        if not valid:
            return {}
        config = SERVICE_CONFIGS[ServiceName.CIVITAI]
        url = f"{config.base_url}/model-versions/by-hash"
        data = await self._request_with_retry(
            ServiceName.CIVITAI, url, method="POST", json_body=[h.upper() for h in valid])
        if data is None:
            return None
        if not isinstance(data, list):
            logger.warning("Civitai bulk lookup returned an unexpected shape")
            return None

        wanted = set(valid)
        out = {}
        for version in data:
            if not isinstance(version, dict):
                continue
            for file_entry in version.get("files") or []:
                if not isinstance(file_entry, dict):
                    continue
                file_sha = str((file_entry.get("hashes") or {}).get("SHA256", "")).strip().lower()
                if file_sha in wanted:
                    # The same file can be uploaded as several models (re-uploads,
                    # mirrors). Keep the best one: with preview images first,
                    # then the oldest upload (the original).
                    current = out.get(file_sha)
                    if current is None or _version_rank(version) < _version_rank(current):
                        out[file_sha] = version
        logger.info(f"Civitai bulk lookup: {len(out)}/{len(valid)} hashes matched in one request")
        return out

    def _bulk_enabled(self) -> bool:
        if shared is None or not hasattr(shared, "opts") or shared.opts is None:
            return True
        return bool(shared.opts.data.get(KEY_BULK_HASH_LOOKUP, True))

    def _get_batcher(self) -> "_CivitaiHashBatcher":
        if getattr(self, "_civitai_batcher", None) is None:
            self._civitai_batcher = _CivitaiHashBatcher(self)
        return self._civitai_batcher

    async def _civitai_version_by_hash(self, sha256: str, config: ServiceConfig) -> Optional[dict]:
        """Version object for a hash, via the bulk endpoint when possible."""
        if self._bulk_enabled() and len(str(sha256).strip()) == 64:
            result = await self._get_batcher().resolve(sha256)
            if result is not BULK_BATCH_FAILED:
                if result is None:
                    # A miss in the civitai.red bulk answer: ask civitai.com directly.
                    result = await self._request_once(
                        ServiceName.CIVITAI,
                        f"{CIVITAI_FALLBACK_BASE_URL}{config.hash_endpoint_template.format(hash=sha256)}")
                    if result:
                        logger.info("Civitai: found via civitai.com fallback")
                return result
        hash_url = f"{config.base_url}{config.hash_endpoint_template.format(hash=sha256)}"
        return await self._request_with_retry(ServiceName.CIVITAI, hash_url)

    async def lookup_by_hash(self, sha256: str, filename: str = "",
                             model_type: str = "") -> Optional[ModelMetadata]:
        """Look up model metadata on Civitai by SHA256 hash (batched when possible)."""
        logger.info(f"Checking {model_type}: {filename} on Civitai")
        config = SERVICE_CONFIGS[ServiceName.CIVITAI]
        raw_data = await self._civitai_version_by_hash(sha256, config)
        if not raw_data:
            logger.debug("No result from civitai for hash")
            return None
        return await self._parse_civitai(raw_data, config, sha256)

    async def _parse_civitai(self, version_data: dict,
                                 config: ServiceConfig,
                                 sha256: str = "") -> Optional[ModelMetadata]:
        """Parse Civitai response (ModelVersion) and fetch model detail for tags."""
        model_id = version_data.get("modelId", 0)
        version_id = version_data.get("id", 0)

        logger.debug(
            f"Civitai: matched modelId={model_id}, versionId={version_id}, "
            f"baseModel={version_data.get('baseModel', 'Unknown')}"
        )

        # Fetch full model for tags
        model_data = None
        if model_id and config.needs_detail_call:
            detail_url = f"{config.base_url}{config.model_detail_endpoint.format(model_id=model_id)}"
            logger.debug("Civitai: fetching model detail")
            model_data = await self._request_with_retry(ServiceName.CIVITAI, detail_url)

        domain = _civitai_link_domain()
        external_url = f"https://{domain}/models/{model_id}?modelVersionId={version_id}"

        raw_tags = (model_data or {}).get("tags", [])
        tags = [t if isinstance(t, str) else str(t) for t in raw_tags]
        logger.debug(f"Civitai: model — {len(tags)} tag(s)")

        # Extract deep hashes and file metadata
        hashes_dict = {}
        file_meta = {}
        files = version_data.get("files", [])
        matched_file = None
        if sha256:
            wanted = str(sha256).strip().lower()
            matched_file = next(
                (f for f in files if isinstance(f, dict) and
                 str((f.get("hashes") or {}).get("SHA256", "")).lower() == wanted), None)
        if files:
            primary_file = matched_file or files[0]
            if matched_file is None:
                for f in files:
                    if f.get("type") == "Model":
                        primary_file = f
                        break
            hashes_dict = primary_file.get("hashes", {})
            file_meta = {
                "name": primary_file.get("name", ""),
                "sizeKB": primary_file.get("sizeKB"),
                "type": primary_file.get("type", ""),
                "metadata": primary_file.get("metadata", {})
            }

        preview_images = [
            {
                "url": img.get("url", ""),
                "fallback_urls": _civitai_url_alternatives(img.get("url", "")),
                "width": img.get("width"),
                "height": img.get("height"),
                "nsfw": resolve_nsfw_rating(img),
                "type": img.get("type", "image")
            }
            for img in version_data.get("images", [])
        ]
        # Documented behaviour: images[] respects the caller's browsing level and is
        # dropped entirely when the parent model is taken down; on the "green" domain
        # or from restricted regions results are SFW-filtered regardless of params.
        mode = ((version_data.get("model") or {}).get("mode")
                or (model_data or {}).get("mode"))
        if mode:
            logger.warning(f"Civitai: model {model_id} is marked {mode} - "
                           "files and/or preview images may be unavailable")

        if not preview_images and version_id:
            # Documented fallback: the gallery endpoint can still return images for
            # this version when the version payload itself came back without any.
            logger.info(f"Civitai: version {version_id} returned no preview images, "
                        "querying the images endpoint")
            gallery = await self._request_with_retry(
                ServiceName.CIVITAI,
                f"{config.base_url}/images?modelVersionId={version_id}&limit=12&sort=Most%20Reactions")
            items = (gallery or {}).get("items") or []
            preview_images = [
                {
                    "url": img.get("url", ""),
                    "fallback_urls": _civitai_url_alternatives(img.get("url", "")),
                    "width": img.get("width"),
                    "height": img.get("height"),
                    "nsfw": resolve_nsfw_rating(img),
                    "type": img.get("type", "image"),
                }
                for img in items if img.get("url")
            ]
            if preview_images:
                logger.info(f"Civitai: recovered {len(preview_images)} image(s) from the gallery")
            else:
                preview_images = await self.civitai_com_images(version_id, sha256)
                if preview_images:
                    logger.info(f"Civitai: {len(preview_images)} preview image(s) from civitai.com")
                else:
                    logger.warning("Civitai: no images available for this version (browsing "
                                   "level, region filtering, or moderation)")

        raw_response = {
            "version_data": version_data,
            "model_data": model_data
        }

        name = (model_data or {}).get("name", version_data.get("name", "Unknown"))
        model_type = (model_data or {}).get("type", "Unknown")
        # The hash may belong to a bundled extra file (a VAE or text encoder shipped
        # inside a checkpoint version). Then describe that file, not the checkpoint.
        component = str((matched_file or {}).get("type") or "")
        if component and component not in self._MAIN_FILE_TYPES:
            logger.info(f"Civitai: hash matches the {component} file bundled with "
                        f"'{name}' (model {model_id})")
            model_type = "VAE" if component.upper() == "VAE" else component
            name = f"{name} ({component})"

        return ModelMetadata(
            model_id=model_id,
            version_id=version_id,
            name=name,
            base_model=sanitize_base_model(version_data.get("baseModel", "Unknown")),
            model_type=model_type,
            tags=tags,
            trained_words=version_data.get("trainedWords", []),
            external_url=external_url,
            preview_images=preview_images,
            description=version_data.get("description", ""),
            source=ServiceName.CIVITAI.value,
            version_name=version_data.get("name", ""),
            hashes=hashes_dict,
            file_metadata=file_meta,
            raw_response=raw_response,
        )

    async def civitai_com_images(self, version_id, sha256: str = "") -> List[dict]:
        """Preview images as served by civitai.com, used when civitai.red has
        none or none of them could be downloaded. Tries the version's images,
        its gallery, and finally the version civitai.com returns for the file
        hash (a hash can belong to another version that does have images)."""
        items = []
        if version_id:
            version = await self._request_once(
                ServiceName.CIVITAI, f"{CIVITAI_FALLBACK_BASE_URL}/model-versions/{version_id}")
            items = (version or {}).get("images") or []
            if not items:
                gallery = await self._request_once(
                    ServiceName.CIVITAI,
                    f"{CIVITAI_FALLBACK_BASE_URL}/images?modelVersionId={version_id}"
                    f"&limit=12&sort=Most%20Reactions")
                items = (gallery or {}).get("items") or []
        if not items and sha256:
            by_hash = await self._request_once(
                ServiceName.CIVITAI, f"{CIVITAI_FALLBACK_BASE_URL}/model-versions/by-hash/{sha256}")
            items = (by_hash or {}).get("images") or []
        return [
            {
                "url": img.get("url", ""),
                "fallback_urls": _civitai_url_alternatives(img.get("url", "")),
                "width": img.get("width"),
                "height": img.get("height"),
                "nsfw": resolve_nsfw_rating(img),
                "type": img.get("type", "image"),
            }
            for img in items if isinstance(img, dict) and img.get("url")
        ]

    async def metadata_from_url(self, url: str) -> Optional[ModelMetadata]:
        """Full metadata (incl. preview images) for a page the user entered as
        source URL, or None if the URL is not a model page we can read.

        - Civitai model page (civitai.red / .com / .green): the version from
          ``?modelVersionId=``, otherwise the model's first version.
        """
        url = str(url or "").strip()
        if not re.match(r"^https?://", url, re.IGNORECASE):
            return None
        from urllib.parse import urlparse, parse_qs
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        model_match = re.search(r"/models/(\d+)", parsed.path)

        if re.search(r"(^|\.)civitai\.(red|com|green)$", host):
            version_ids = parse_qs(parsed.query).get("modelVersionId") or []
            version_id = _to_int(version_ids[0]) if version_ids else 0
            if not version_id and model_match:
                model = await self._request_with_retry(
                    ServiceName.CIVITAI, f"{CIVITAI_BASE_URL}/models/{model_match.group(1)}")
                versions = [v for v in ((model or {}).get("modelVersions") or []) if isinstance(v, dict)]
                if versions:
                    version_id = _to_int(versions[0].get("id"))
            if not version_id:
                return None
            version = await self._request_with_retry(
                ServiceName.CIVITAI, f"{CIVITAI_BASE_URL}/model-versions/{version_id}")
            if not isinstance(version, dict) or not version.get("id"):
                return None
            # Same parser as a hash match: model detail for tags, gallery and
            # civitai.com fallbacks when the version itself has no images.
            return await self._parse_civitai(version, SERVICE_CONFIGS[ServiceName.CIVITAI])

        return None

    async def preview_images_from_url(self, url: str) -> List[dict]:
        """Preview image candidates for a URL: a direct image link (.jpg/.png/
        .webp ...) or the images of a Civitai model page."""
        url = str(url or "").strip()
        if not re.match(r"^https?://", url, re.IGNORECASE):
            return []
        from urllib.parse import urlparse
        if re.search(r"\.(jpe?g|png|webp|avif|gif)$", urlparse(url).path, re.IGNORECASE):
            return [{"url": url, "fallback_urls": _civitai_url_alternatives(url),
                     "width": None, "height": None, "nsfw": "", "type": "image"}]
        meta = await self.metadata_from_url(url)
        return list(meta.preview_images or []) if meta else []

    # Civitai file types that are the version's main file (anything else, e.g.
    # "VAE" or "Text Encoder", is a bundled extra).
    _MAIN_FILE_TYPES = {"Model", "Pruned Model", "Diffusion Model", "UNet", "Negative"}

    async def get_latest_version(self, model_id, source: ServiceName,
                                 current_version_id=0,
                                 current_version_name: str = "",
                                 current_base_model: str = "",
                                 sha256: str = "",
                                 model_type: str = "") -> Optional[LatestVersion]:
        """
        Return the version the installed one should be updated to, or None if the
        model can't be found / has no usable versions.

        Many creators publish the same release in several formats (``AIO-FP8`` /
        ``AIO-BF16``, ``pruned`` / ``full``, GGUF quants). Those are not updates,
        so ``pick_update_version`` ignores newer versions that only differ from
        the installed one in such format tokens. When nothing qualifies, the
        installed version itself is returned (= up to date).

        The same goes for a file that is only bundled with another model
        (``sha256`` / ``model_type`` identify it): a new version of a checkpoint
        is no update for the VAE that was shipped with it.

        Civitai: GET /models/{id} -> modelVersions[] (only Public + Published).
        """
        if not model_id:
            return None

        config = SERVICE_CONFIGS[source]
        data = await self._request_with_retry(source, f"{config.base_url}/models/{model_id}")
        if not isinstance(data, dict):
            return None

        raw = [v for v in (data.get("modelVersions") or []) if isinstance(v, dict)]
        public = [v for v in raw
                  if (v.get("availability") or "Public") == "Public"
                  and (v.get("status") or "Published") == "Published"]
        raw = public or raw

        versions = [{
            "id": _to_int(v.get("id")),
            "name": v.get("name") or "",
            "published": str(v.get("publishedAt") or v.get("createdAt") or ""),
            "base": sanitize_base_model(v.get("baseModel") or "Unknown"),
        } for v in raw if _to_int(v.get("id"))]
        if not versions:
            return None

        current_id = _to_int(current_version_id)
        if self._is_bundled_file(data, current_id, sha256, model_type):
            chosen = next((v for v in versions if v["id"] == current_id),
                          {"id": current_id, "name": current_version_name,
                           "published": "", "base": current_base_model})
        else:
            chosen = pick_update_version(versions, current_id,
                                         current_version_name, current_base_model)
        vid = chosen["id"]
        link = f"https://{_civitai_link_domain()}/models/{model_id}?modelVersionId={vid}"
        return LatestVersion(
            version_id=vid, version_name=chosen["name"],
            published_at=chosen["published"], external_url=link,
            base_model=chosen.get("base", ""),
        )

    def _is_bundled_file(self, model: dict, version_id: int, sha256: str,
                         model_type: str) -> bool:
        """Is this file only an extra of a model from another category (e.g. a
        VAE attached to a checkpoint)?"""
        category = MODEL_TYPES.get(normalize_model_type(model_type))
        if not sha256 or not category or model.get("type") in category["civitai"]:
            return False
        for version in model.get("modelVersions") or []:
            if not isinstance(version, dict) or _to_int(version.get("id")) != version_id:
                continue
            for entry in version.get("files") or []:
                file_sha = str((entry.get("hashes") or {}).get("SHA256", "")).lower()
                if file_sha == sha256.strip().lower():
                    return entry.get("type") not in self._MAIN_FILE_TYPES
        return False


def _version_rank(version: dict) -> tuple:
    """Sort key for versions sharing one file hash: lower is better."""
    has_images = bool(version.get("images"))
    return (0 if has_images else 1, _to_int(version.get("modelId")), _to_int(version.get("id")))


def _to_int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


# Version-name tokens that describe a file format / precision, not a release.
_FORMAT_TOKENS = {
    "fp8", "fp16", "bf16", "fp32", "fp4", "nvfp4", "mxfp4", "int8", "int4", "nf4", "gguf",
    "e4m3fn", "e5m2", "e4m3", "scaled", "pruned", "full", "ema", "noema", "svdq",
    "nunchaku", "convrot", "safetensors", "ckpt", "unet", "only", "model", "fp8e4m3fn",
}

# Edition labels: parallel flavours of a model, never an update of each other
# (MOSS Image "SFT" / "Base", Anima "base" / "turbo", Flux "Dev" / "Schnell" ...).
_EDITION_TOKENS = {
    "base", "sft", "turbo", "distilled", "distill", "lightning", "hyper", "lcm",
    "inpaint", "inpainting", "refiner", "dev", "schnell", "lite", "mini",
}

# "v2", "V4.1", "v5.0", "1.1" (a bare integer like "Krea 2" is not a version).
_VERSION_RE = re.compile(r"(?<![a-z0-9])v(\d+(?:\.\d+)*)|(?<![a-z0-9.])(\d+\.\d+(?:\.\d+)*)")


def _version_of(name: str):
    """Version number in a version name as a tuple, e.g. 'Anima_v5.0' -> (5, 0)."""
    match = _VERSION_RE.search(str(name or "").lower())
    if not match:
        return None
    return tuple(int(x) for x in (match.group(1) or match.group(2)).split("."))


def _editions(name: str) -> frozenset:
    return frozenset(t for t in re.split(r"[^a-z0-9]+", str(name or "").lower())
                     if t in _EDITION_TOKENS)


def _release_words(name: str) -> tuple:
    """Name words without format, edition and version tokens."""
    words = []
    for t in re.split(r"[^a-z0-9]+", str(name or "").lower()):
        if not t or t in _FORMAT_TOKENS or t in _EDITION_TOKENS or _QUANT_RE.match(t):
            continue
        if re.fullmatch(r"v?\d+", t):
            continue
        words.append(t)
    return tuple(words)


def is_newer_release(current_name: str, other_name: str) -> bool:
    """Can ``other_name`` be a newer release of the same flavour as ``current_name``?

    - another edition (base vs turbo, SFT vs Base ...): no
    - both carry a version number: only if it is higher
    - otherwise: only if the names agree apart from format / edition / version
      tokens (lazyhand vs lazywet or lazyneg v3, clear vs half-natural are
      different flavours, not updates)
    """
    if _editions(current_name) != _editions(other_name):
        return False
    cur_ver, other_ver = _version_of(current_name), _version_of(other_name)
    if cur_ver and other_ver:
        return other_ver > cur_ver
    return _release_words(current_name) == _release_words(other_name)

# Versions published this close to the installed one are parallel variants of
# the same release (creators upload SFT + Base, FP8 + BF16 ... together).
SAME_RELEASE_WINDOW_HOURS = 24


def _published_ts(value) -> Optional[float]:
    from datetime import datetime
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def is_same_release(current: dict, other: dict) -> bool:
    """True if ``other`` was published within the same-release window of ``current``."""
    a, b = _published_ts(current.get("published")), _published_ts(other.get("published"))
    if a is None or b is None:
        return False
    return abs(b - a) < SAME_RELEASE_WINDOW_HOURS * 3600
_QUANT_RE = re.compile(r"^(q\d+(_k)?(_[a-z0-9]+)?|q\d+_\d+|iq\d+(_[a-z]+)?|\d+bit|w\d+a\d+)$")


def _split_version_name(name: str):
    """(release tokens, format tokens) of a version name."""
    tokens = []
    for word in re.split(r"[^a-z0-9._]+", str(name or "").lower()):
        if _QUANT_RE.match(word):          # keep GGUF quants like q4_k_m whole
            tokens.append(word)
        else:
            tokens.extend(t for t in word.split("_") if t)
    tokens = [t for t in tokens if t]
    fmt = {t for t in tokens if t in _FORMAT_TOKENS or _QUANT_RE.match(t)}
    release = tuple(t for t in tokens if t not in fmt)
    return release, frozenset(fmt)


def is_format_variant(name_a: str, name_b: str) -> bool:
    """True if two version names are the same release in different formats."""
    rel_a, fmt_a = _split_version_name(name_a)
    rel_b, fmt_b = _split_version_name(name_b)
    return rel_a == rel_b and fmt_a != fmt_b


def _base_key(base) -> str:
    value = sanitize_base_model(base).strip().lower()
    return "" if value in ("", "unknown") else value   # "other" is a base of its own


def pick_update_version(versions: List[dict], current_id: int, current_name: str,
                        current_base: str = "") -> dict:
    """Pick the version to offer as update from [{id, name, published, base}].

    Only a newer version for the *same base model* as the installed file counts
    (an Illustrious LoRA is never "updated" to its Flux Klein version), and
    never one that is just another format or edition of it (FP8 / BF16 / GGUF,
    SFT / Base ...) or that was published together with it (within
    SAME_RELEASE_WINDOW_HOURS); the same format is preferred. When nothing qualifies, the installed version is
    returned (= up to date). Without a known installed version: the newest.
    """
    newest = max(versions, key=lambda v: v["id"])
    if not current_id:
        return newest
    current = next((v for v in versions if v["id"] == current_id),
                   {"id": current_id, "name": current_name, "published": "", "base": current_base})
    cur_name = current_name or current["name"]
    cur_base = _base_key(current_base or current.get("base"))
    _, cur_fmt = _split_version_name(cur_name)

    candidates = []
    for v in versions:
        if v["id"] <= current_id or is_format_variant(cur_name, v["name"]):
            continue
        if is_same_release(current, v):
            continue  # uploaded together with the installed version: a variant
        cur_ts, v_ts = _published_ts(current.get("published")), _published_ts(v.get("published"))
        if cur_ts is not None and v_ts is not None and v_ts < cur_ts:
            continue  # published before the installed version: not newer
        if cur_name and v["name"] and not is_newer_release(cur_name, v["name"]):
            continue  # another edition / flavour, or not a higher version number
        base = _base_key(v.get("base"))
        if cur_base and base and base != cur_base:
            continue  # version for another architecture: not an update
        candidates.append(v)
    if not candidates:
        return current
    same_format = [v for v in candidates if _split_version_name(v["name"])[1] == cur_fmt]
    return max(same_format or candidates, key=lambda v: v["id"])


def _civitai_link_domain() -> str:
    """Domain for Civitai API calls and model links: always civitai.red."""
    return CIVITAI_DOMAIN


def _civitai_url_alternatives(url: str) -> List[str]:
    """Alternative forms of a Civitai image URL, tried if the given one fails.

    Civitai image URLs usually carry a transform segment such as
    ``/width=450/`` or ``/anim=false,width=450/``. Those segments are served by
    an image-resizing layer that can 404 while the untransformed object is fine,
    so the stripped URL is queued as a fallback.
    """
    alts = []
    if not url or "civitai" not in url:
        return alts
    stripped = re.sub(r"/(?:[a-zA-Z]+=[^/]*)(?:,[a-zA-Z]+=[^/]*)*/", "/", url)
    if stripped != url:
        alts.append(stripped)
    return alts


def resolve_nsfw_rating(img: dict) -> str:
    """Safely extract and map the NSFW rating string from Civitai's nsfwLevel or nsfw keys."""
    nsfw_level = img.get("nsfwLevel")
    if nsfw_level is not None:
        if isinstance(nsfw_level, str):
            if nsfw_level.isdigit():
                nsfw_level = int(nsfw_level)
            else:
                return nsfw_level

        if isinstance(nsfw_level, int):
            if nsfw_level == 1:
                return "None"
            elif nsfw_level == 2:
                return "Soft"
            elif nsfw_level == 4:
                return "Mature"
            elif nsfw_level >= 8:
                return "X"

    raw_nsfw = img.get("nsfw")
    if isinstance(raw_nsfw, bool):
        return "Mature" if raw_nsfw else "None"
    elif isinstance(raw_nsfw, str):
        return raw_nsfw
    return "None"

