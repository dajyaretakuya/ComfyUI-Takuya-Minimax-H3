"""
ComfyUI-Takuya-H3
This custom node for ComfyUI provides automation suite for generating MiniMax H3 prompts.

This integration script follows GPL-3.0 License.
When using or modifying this code, please respect both the original model licenses
and this integration's license terms.

Source: https://github.com/takuya/h3-promptor
"""

from .provider_base import LLMProvider, LLMResponse
from .utils import log_info


class LocalProvider(LLMProvider):
    """
    Placeholder for a local model provider (e.g. llama.cpp, vLLM, Ollama).

    TODO: Implement local model inference.
    Currently raises NotImplementedError — use 'qwen_deepseek' instead.
    """

    def __init__(self, api_base="", api_key="", model="", config=None):
        super().__init__(api_base, api_key, model)
        config = config or {}
        self.local_model = config.get("local_model", model or "local")

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        base64_images: list[str] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        model: str | None = None,
    ) -> LLMResponse:
        model_name = model or self.local_model
        log_info(f"Local request (NOT IMPLEMENTED) | model={model_name}")
        return LLMResponse(
            error=(
                "Local provider is not yet implemented. "
                "Please switch to 'qwen_deepseek' or implement "
                "the chat() method in py/provider_local.py."
            ),
            model=model_name,
        )

    def is_available(self) -> bool:
        return False
