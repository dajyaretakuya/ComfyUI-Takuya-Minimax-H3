"""
ComfyUI-Takuya-H3
This custom node for ComfyUI provides automation suite for generating MiniMax H3 prompts.

This integration script follows GPL-3.0 License.
When using or modifying this code, please respect both the original model licenses
and this integration's license terms.

Source: https://github.com/takuya/h3-promptor
"""

import base64
import hashlib
import hmac
import time
import uuid
from urllib.parse import quote

import requests

from .provider_base import LLMProvider, LLMResponse
from .utils import log_debug, log_error, log_warning, log_info


REQUEST_TIMEOUT = 120
MAX_RETRIES = 1
RETRY_DELAY = 2.0


class QwenDeepSeekProvider(LLMProvider):
    """
    Composite provider: Qwen VL for vision analysis, Qwen text for generation.

    When base64_images are provided, routes to Qwen VL (qwen3-vl-flash).
    When base64_images is None, routes to Qwen text (qwen3.7-flash, thinking=off).

    OSS upload and signing uses pure Python (hmac + requests) — no oss2 dependency.
    """

    def __init__(self, api_base="", api_key="", model="", config=None):
        super().__init__(api_base, api_key, model)
        config = config or {}

        # --- shared DashScope config ---
        self.qwen_api_base = config.get(
            "qwen_api_base",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ).rstrip("/")
        self.qwen_api_key = config.get("qwen_api_key", api_key)

        # VL model
        self.qwen_vl_model = config.get("qwen_vl_model", "qwen3-vl-flash")

        # Text model (reuses DashScope, defaults to fast flash model)
        self.qwen_text_model = config.get("qwen_text_model", "qwen3.7-flash")

        # --- OSS config ---
        self.oss_endpoint = config.get("oss_endpoint", "")
        self.oss_bucket = config.get("oss_bucket", "")
        self.oss_access_key_id = config.get("oss_access_key_id", "")
        self.oss_access_key_secret = config.get("oss_access_key_secret", "")
        self.oss_url_expires = int(config.get("oss_url_expires", 3600))
        self._oss_base_url = (
            f"https://{self.oss_bucket}.{self.oss_endpoint}"
            if self.oss_bucket and self.oss_endpoint
            else ""
        )

    # ------------------------------------------------------------------
    # OSS helpers (pure Python — no oss2 dependency)
    # ------------------------------------------------------------------

    def _oss_auth_header(self, method: str, object_key: str,
                         content_type: str = "",
                         date_str: str = "") -> str:
        """Build OSS Authorization header (V1 signing)."""
        secret = self.oss_access_key_secret
        ak = self.oss_access_key_id

        content_md5 = ""
        date = date_str or time.strftime(
            "%a, %d %b %Y %H:%M:%S GMT", time.gmtime(),
        )
        canonicalized_resource = f"/{self.oss_bucket}/{object_key}"

        sts = (
            f"{method}\n"
            f"{content_md5}\n"
            f"{content_type}\n"
            f"{date}\n"
            f"{canonicalized_resource}"
        )
        sig = base64.b64encode(
            hmac.new(secret.encode(), sts.encode(), hashlib.sha1).digest()
        ).decode()
        return f"OSS {ak}:{sig}", date

    def _oss_signed_url(self, object_key: str, expires: int) -> str:
        """Generate a pre-signed download URL (V1 signing)."""
        secret = self.oss_access_key_secret
        ak = self.oss_access_key_id

        sts = f"GET\n\n\n{expires}\n/{self.oss_bucket}/{object_key}"
        sig = base64.b64encode(
            hmac.new(secret.encode(), sts.encode(), hashlib.sha1).digest()
        ).decode()

        return (
            f"{self._oss_base_url}/{object_key}"
            f"?OSSAccessKeyId={ak}"
            f"&Expires={expires}"
            f"&Signature={quote(sig, safe='')}"
        )

    def _oss_config_ok(self) -> str | None:
        """Return an error message if OSS is not configured, or None if OK."""
        missing = []
        if not self.oss_endpoint:
            missing.append("oss_endpoint")
        if not self.oss_bucket:
            missing.append("oss_bucket")
        if not self.oss_access_key_id:
            missing.append("oss_access_key_id")
        if not self.oss_access_key_secret:
            missing.append("oss_access_key_secret")
        if missing:
            return f"OSS not fully configured. Missing: {', '.join(missing)}."
        return None

    def _upload_and_sign(self, img_b64: str, index: int) -> str:
        """
        Upload a base64 JPEG image to OSS and return a signed download URL.

        Raises RuntimeError on failure.
        """
        oss_err = self._oss_config_ok()
        if oss_err:
            raise RuntimeError(oss_err)

        image_bytes = base64.b64decode(img_b64)
        object_key = (
            f"comfyui-h3-promptor/{uuid.uuid4().hex}_{index}.jpg"
        )

        # Upload via PUT
        auth_header, date = self._oss_auth_header(
            "PUT", object_key, content_type="image/jpeg",
        )
        try:
            r = requests.put(
                f"{self._oss_base_url}/{object_key}",
                data=image_bytes,
                headers={
                    "Date": date,
                    "Content-Type": "image/jpeg",
                    "Authorization": auth_header,
                },
                timeout=60,
            )
            if r.status_code != 200:
                raise RuntimeError(
                    f"OSS upload returned HTTP {r.status_code}: "
                    f"{r.text[:300]}"
                )
            log_debug(f"OSS upload OK: {object_key}")
        except requests.RequestException as e:
            raise RuntimeError(f"OSS upload failed for frame {index}: {e}")

        # Generate signed URL
        expires_ts = int(time.time()) + self.oss_url_expires
        signed_url = self._oss_signed_url(object_key, expires_ts)
        log_debug(
            f"OSS signed URL generated, expires in {self.oss_url_expires}s"
        )
        return signed_url

    # ------------------------------------------------------------------
    # Chat dispatch
    # ------------------------------------------------------------------

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        base64_images: list[str] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        model: str | None = None,
    ) -> LLMResponse:
        """Dispatch to Qwen VL or DeepSeek based on presence of images."""
        if base64_images:
            return self._chat_qwen_vl(
                system_prompt, user_message, base64_images,
                temperature, max_tokens, model,
            )
        else:
            return self._chat_qwen_text(
                system_prompt, user_message,
                temperature, max_tokens, model,
            )

    # ------------------------------------------------------------------
    # Qwen VL (DashScope openai-compatible)
    # ------------------------------------------------------------------

    def _build_image_content(self, base64_images: list[str]) -> tuple[list[dict], bool]:
        """
        Build image content blocks for the Qwen VL API.

        Tries OSS signed URLs first (if configured). Falls back to base64
        data URIs if OSS is not configured or upload fails.

        Returns:
            (content_blocks, used_oss) — list of content dicts and a flag
            indicating whether OSS URLs were used.
        """
        # Try OSS if configured
        if self._oss_config_ok() is None:
            image_urls = []
            oss_failed = False
            for i, img_b64 in enumerate(base64_images):
                try:
                    signed_url = self._upload_and_sign(img_b64, i)
                    image_urls.append(signed_url)
                except RuntimeError as e:
                    log_warning(f"OSS upload failed, falling back to base64: {e}")
                    oss_failed = True
                    break

            if not oss_failed:
                blocks = []
                for u in image_urls:
                    blocks.append({
                        "type": "image_url",
                        "image_url": {"url": u},
                    })
                return blocks, True

        # Fallback: base64 data URIs (Qwen VL natively supports this)
        blocks = []
        for img_b64 in base64_images:
            blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
            })
        return blocks, False

    def _chat_qwen_vl(
        self,
        system_prompt: str,
        user_message: str,
        base64_images: list[str],
        temperature: float,
        max_tokens: int,
        model: str | None,
    ) -> LLMResponse:
        model_name = model or self.qwen_vl_model
        url = f"{self.qwen_api_base}/chat/completions"

        headers = {
            "Content-Type": "application/json",
        }
        if self.qwen_api_key:
            headers["Authorization"] = f"Bearer {self.qwen_api_key}"

        # Build image content (OSS signed URLs preferred, base64 fallback)
        image_blocks, used_oss = self._build_image_content(base64_images)

        user_content = list(image_blocks)
        user_content.append({"type": "text", "text": user_message})

        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        via = "OSS" if used_oss else "base64"
        log_info(
            f"Qwen VL request → {url} | model={model_name} | "
            f"images={len(base64_images)} ({via}) | temp={temperature}"
        )

        return self._send_request(
            url, headers, payload, model_name,
            provider_label="Qwen VL",
        )

    # ------------------------------------------------------------------
    # Qwen text generation (DashScope, thinking disabled for speed)
    # ------------------------------------------------------------------

    def _chat_qwen_text(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float,
        max_tokens: int,
        model: str | None,
    ) -> LLMResponse:
        model_name = model or self.qwen_text_model
        url = f"{self.qwen_api_base}/chat/completions"

        headers = {
            "Content-Type": "application/json",
        }
        if self.qwen_api_key:
            headers["Authorization"] = f"Bearer {self.qwen_api_key}"

        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": False,  # disable reasoning for speed
        }

        log_info(
            f"Qwen text request → {url} | model={model_name} | "
            f"thinking=off | temp={temperature} | max_tokens={max_tokens}"
        )

        return self._send_request(
            url, headers, payload, model_name,
            provider_label="Qwen Text",
        )

    # ------------------------------------------------------------------
    # Shared HTTP request logic (OpenAI-compatible response format)
    # ------------------------------------------------------------------

    def _send_request(
        self,
        url: str,
        headers: dict,
        payload: dict,
        model_name: str,
        provider_label: str = "",
    ) -> LLMResponse:
        """Send an OpenAI-compatible chat completion request with retries."""
        label = f"[{provider_label}] " if provider_label else ""

        for attempt in range(MAX_RETRIES + 1):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )

                # Auth errors
                if response.status_code in (401, 403):
                    body = ""
                    try:
                        body = response.json()
                    except Exception:
                        body = response.text[:300]
                    return LLMResponse(
                        error=(
                            f"{label}Authentication failed "
                            f"(HTTP {response.status_code}). "
                            f"Please check your API key. "
                            f"Response: {body}"
                        ),
                        model=model_name,
                    )

                # Rate limit
                if response.status_code == 429:
                    return LLMResponse(
                        error=(
                            f"{label}Rate limited (HTTP 429). "
                            f"Try again later."
                        ),
                        model=model_name,
                    )

                # Server errors — retry
                if response.status_code >= 500:
                    if attempt < MAX_RETRIES:
                        log_warning(
                            f"{label}Server error {response.status_code}, "
                            f"retrying in {RETRY_DELAY}s..."
                        )
                        time.sleep(RETRY_DELAY)
                        continue
                    return LLMResponse(
                        error=(
                            f"{label}Server error "
                            f"(HTTP {response.status_code}) "
                            f"after retries."
                        ),
                        model=model_name,
                    )

                # Other HTTP errors
                if not response.ok:
                    return LLMResponse(
                        error=(
                            f"{label}HTTP {response.status_code}: "
                            f"{response.text[:300]}"
                        ),
                        model=model_name,
                    )

                # Parse successful response
                data = response.json()
                choices = data.get("choices", [])
                if not choices:
                    return LLMResponse(
                        error=f"{label}No choices in API response.",
                        model=model_name,
                    )

                content = choices[0].get("message", {}).get("content", "")
                if not content:
                    finish_reason = choices[0].get("finish_reason", "")
                    if finish_reason and finish_reason != "stop":
                        return LLMResponse(
                            error=(
                                f"{label}Response finished with "
                                f"'{finish_reason}' and no content."
                            ),
                            model=model_name,
                        )

                usage = data.get("usage", {})

                log_debug(
                    f"{label}Response ← {len(content)} chars | "
                    f"tokens: {usage.get('total_tokens', '?')}"
                )

                return LLMResponse(
                    content=content,
                    model=data.get("model", model_name),
                    usage=usage,
                )

            except requests.exceptions.Timeout:
                if attempt < MAX_RETRIES:
                    log_warning(
                        f"{label}Request timed out, "
                        f"retrying in {RETRY_DELAY}s..."
                    )
                    time.sleep(RETRY_DELAY)
                    continue
                return LLMResponse(
                    error=(
                        f"{label}Request timed out "
                        f"after {REQUEST_TIMEOUT}s."
                    ),
                    model=model_name,
                )

            except requests.exceptions.ConnectionError:
                return LLMResponse(
                    error=(
                        f"{label}Cannot connect to {url}. "
                        f"Please check your network and API base URL."
                    ),
                    model=model_name,
                )

            except Exception as e:
                return LLMResponse(
                    error=f"{label}Unexpected error: {str(e)}",
                    model=model_name,
                )

        return LLMResponse(
            error=f"{label}Max retries exceeded.",
            model=model_name,
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Check whether the DashScope endpoint is reachable."""
        try:
            headers = {}
            if self.qwen_api_key:
                headers["Authorization"] = f"Bearer {self.qwen_api_key}"
            r = requests.get(
                f"{self.qwen_api_base}/models",
                headers=headers,
                timeout=10,
            )
            return r.ok
        except Exception:
            return False
