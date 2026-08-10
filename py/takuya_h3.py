"""
Takuya H3 — single-node MiniMax H3 prompt generator.
VL analysis + LLM generation combined in one pass.

Source: https://github.com/takuya/h3-promptor
"""

import json
import re

from .config_manager import get_config_manager
from .provider_qwen_deepseek import QwenDeepSeekProvider
from .provider_local import LocalProvider
from .post_processor import PostProcessor
from .utils import log_info, log_error, log_warning, tensor_to_base64


PROVIDERS = ["qwen_deepseek", "local"]


# ---------------------------------------------------------------------------
# Vision analysis prompt (comprehensive — covers all aspects the H3 format needs)
# ---------------------------------------------------------------------------

_VISION_ANALYSIS_SYSTEM = (
    "You are an expert cinematographer, VFX supervisor, and visual analyst. "
    "Analyze the provided images comprehensively for video generation purposes."
)

def _build_vision_user(image_count: int, lang: str) -> str:
    lang_instruction = ""
    if lang.lower() == "chinese":
        lang_instruction = " Write the entire analysis in Simplified Chinese (简体中文)."

    return (
        f"You are given {image_count} reference image(s) for video generation. "
        f"Analyze them comprehensively, covering ALL of these dimensions:\n\n"
        f"1. SUBJECTS — every person, animal, object: appearance, clothing, facial features, "
        f"hair, body type, expressions, poses, identifying details\n"
        f"2. ENVIRONMENT — setting, background, spatial layout, atmosphere, time of day, "
        f"weather, surfaces, textures\n"
        f"3. LIGHTING — direction, quality (hard/soft), color temperature, shadows, "
        f"key light placement, practical lights\n"
        f"4. COMPOSITION — camera framing (close-up/medium/wide), angle (low/high/eye-level), "
        f"depth of field, foreground/background relationship\n"
        f"5. STYLE — artistic style, color palette, film stock emulation, visual aesthetics, mood\n"
        f"6. ACTIONS — any actions, movements, gestures, interactions between subjects\n"
        f"7. PROPS & COSTUMES — notable objects, clothing details, accessories, materials\n\n"
        f"Format: Use labels like [Image 1], [Image 2] to reference each image. "
        f"Be specific with concrete visual descriptors — avoid vague language. "
        f"Write in a single cohesive analysis report, not separate sections per image."
        f"{lang_instruction}"
    )


# ---------------------------------------------------------------------------
# H3 system prompt (based on official full-reference skill + T2V format)
# ---------------------------------------------------------------------------

_H3_SYSTEM_BASE = """You are an expert MiniMax H3 video-generation prompt engineer.

Your job is to write a production-grade H3 prompt from the user's description, duration, and (optionally) a vision analysis report.

## When reference images ARE provided (full-reference mode)

Use the MiniMax H3 full-reference output format with these sections:

subject_definitions:
Define each referenced visual element with labels:
- <Subject N>: reusable persons, objects, environments, clothing, styles
- <Picture N>: a reference image as a concrete frame anchor (first frame, keyframe, last frame)
One line per label. State what the label denotes and its source. Keep labels consistent across all sections.

summary:
One paragraph with a task-type prefix in brackets, e.g.:
- [reference generation] — using images as generation guidance
- [keyframe completion] — using an image as a target frame
- [video continuation + reference generation] — continuing a video with reference assets
Summarize the target video, subjects, shot flow, and reference relationships.

retention_analysis:
One line per reference label describing how the referenced content is preserved:
- fully_preserved / partially_preserved / attribute_transfer / weak_reference
State which shots the label appears in.

detailed_description:
Shot-by-shot description in playback order. For each shot:
- [Shot N] header (first shot has no timestamp; later shots include cut time)
- Visuals: composition, subject placement, environment, lighting
- Actions: movement, state changes, where references appear
- Camera: movement type, speed (tracking shot, static, slow push-in, etc.)
- Sound: synchronous sound events (ambience goes in overall_soundscape)
- Dialogue: use <d>[Language] text</d> with speaker IDs (S1), (S2)
Rate: ~350-500 words. Use reference labels naturally in the shot narrative.

overall_soundscape:
Ambience and continuous physical sounds across the full video.

non_diegetic_music:
Background music (or N/A if none).

## When NO reference images are provided (text-to-video mode)

Generate a clean H3 T2V prompt with these typical sections:
[SCENE] — detailed scene descriptions
[SHOT LIST] — timed shots with camera, action, lighting
[CAMERA] — camera specifications
[PRODUCTION SOUND] — sound design and music

## Universal rules

1. The entire output must be the raw H3 prompt text — no markdown wrappers, no JSON, no explanations
2. Section headers use square brackets: [SECTION NAME]
3. Write with cinema-production-grade precision and vivid detail
4. Do NOT reduce descriptions to plot summaries — describe what IS visible
5. Dialogue belongs in <d>[Language] ...</d> tags
"""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _create_provider(name, config_mgr, config_override=None):
    provider_config = config_mgr.get_provider_config(name)
    if not provider_config:
        raise ValueError(f"Provider '{name}' not configured.")
    if config_override:
        provider_config = {**provider_config, **config_override}
        log_info(f"Applied {len(config_override)} config override(s) for {name}")
    if name == "qwen_deepseek":
        return QwenDeepSeekProvider(config=provider_config)
    elif name == "local":
        return LocalProvider(config=provider_config)
    raise ValueError(f"Unknown provider: {name}")


def _parse_config_json(raw: str) -> dict | None:
    if not raw or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            log_warning("provider_config_json must be a JSON object (dictionary), ignoring.")
            return None
        return parsed
    except json.JSONDecodeError as e:
        log_warning(f"Failed to parse provider_config_json: {e}")
        return None


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class Takuya_H3:
    """
    Takuya H3 — single-node video prompt generator.

    Accepts up to 4 reference images + a text description.
    Internally runs VL analysis (if images provided) then LLM generation
    to produce a complete MiniMax H3 prompt in one pass.
    """

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "description": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Your creative description of the video scene.",
                }),
                "duration": ("INT", {
                    "default": 5, "min": 4, "max": 15, "step": 1,
                    "tooltip": "Target video duration in seconds (4-15).",
                }),
                "output_language": (["English", "Chinese"], {
                    "default": "English",
                    "tooltip": "Language of the generated H3 prompt.",
                }),
                "provider": (PROVIDERS, {
                    "default": "qwen_deepseek",
                    "tooltip": "Provider: qwen_deepseek (VL qwen3-vl-flash + text qwen3.7-flash) or local.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                }),
                "max_tokens": ("INT", {
                    "default": 4096, "min": 256, "max": 8192, "step": 256,
                }),
            },
            "optional": {
                "image_1": ("IMAGE", {"tooltip": "First reference image."}),
                "image_2": ("IMAGE", {"tooltip": "Second reference image."}),
                "image_3": ("IMAGE", {"tooltip": "Third reference image."}),
                "image_4": ("IMAGE", {"tooltip": "Fourth reference image."}),
                "provider_config_json": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": (
                        'JSON to override provider config. '
                        'E.g. {"qwen_api_key":"sk-xxx","oss_endpoint":"oss-cn-shanghai.aliyuncs.com"}'
                    ),
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "generate"
    CATEGORY = "\U0001f9eaAILab/\U0001f3ac Takuya H3"

    def generate(
        self,
        description: str,
        duration: int,
        output_language: str = "English",
        provider: str = "qwen_deepseek",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        image_1=None,
        image_2=None,
        image_3=None,
        image_4=None,
        provider_config_json: str = "",
    ):
        try:
            config_override = _parse_config_json(provider_config_json)
            config_mgr = get_config_manager()
            llm = _create_provider(provider, config_mgr, config_override)

            # --- Step 1: Collect images ---
            base64_images = []
            image_count = 0
            for idx, img in enumerate([image_1, image_2, image_3, image_4]):
                if img is not None:
                    frames = tensor_to_base64(img, max_frames=1)
                    base64_images.extend(frames)
                    image_count += 1

            # --- Step 2: VL analysis (if images present) ---
            vision_context = ""
            if base64_images:
                log_info(f"Running VL analysis on {image_count} image(s)...")
                vl_response = llm.chat(
                    system_prompt=_VISION_ANALYSIS_SYSTEM,
                    user_message=_build_vision_user(image_count, output_language),
                    base64_images=base64_images,
                    temperature=0.2,
                    max_tokens=2048,
                )
                if not vl_response.success:
                    log_error(f"VL analysis failed: {vl_response.error}")
                    return (f"[VL Error] {vl_response.error}",)
                vision_context = vl_response.content.strip()
                log_info(f"VL analysis: {len(vision_context)} chars")

                # dump raw analysis for debugging
                print(f"\n{'─' * 20} RAW VISION ANALYSIS {'─' * 20}")
                print(vision_context)
                print(f"{'─' * 60}\n")

            # --- Step 3: Build H3 prompts ---
            lang_note = ""
            if output_language.lower() == "chinese":
                lang_note = (
                    "\n\nCRITICAL: Write the ENTIRE H3 prompt in Simplified Chinese "
                    "(简体中文). Translate all section headers, technical terms, and "
                    "descriptions. Dialogue inside <d> tags should match the spoken "
                    "language specified by the user."
                )
            else:
                lang_note = (
                    "\n\nCRITICAL: Write the ENTIRE H3 prompt in English."
                )

            # Build the user message
            user_msg_parts = []
            if vision_context:
                user_msg_parts.append(
                    "## REFERENCE IMAGE ANALYSIS (from VL model)\n"
                    f"{vision_context}\n"
                    "## END ANALYSIS\n"
                )
            user_msg_parts.append(
                f"## USER DESCRIPTION\n{description}\n## END DESCRIPTION\n"
            )
            user_msg_parts.append(
                f"## CONSTRAINTS\n"
                f"- Duration: {duration} seconds (~{duration * 24} frames)\n"
                f"- {'No reference images — use T2V format' if not vision_context else 'Reference images provided — use full-reference format'}\n"
            )
            user_msg = "\n".join(user_msg_parts) + lang_note

            # --- Step 4: LLM generation ---
            log_info(
                f"H3 generation | provider={provider} | "
                f"images={image_count} | temp={temperature}"
            )
            response = llm.chat(
                system_prompt=_H3_SYSTEM_BASE,
                user_message=user_msg,
                base64_images=None,  # text-only — VL already done
                temperature=temperature,
                max_tokens=max_tokens,
            )

            if not response.success:
                log_error(response.error)
                return (f"[LLM Error] {response.error}",)

            # dump raw output for debugging
            print(f"\n{'─' * 20} RAW H3 OUTPUT {'─' * 20}")
            print(response.content)
            print(f"{'─' * 60}\n")

            # --- Step 5: Post-process ---
            cleaned = PostProcessor.clean(response.content, "Ref2VA")
            log_info(
                f"Prompt generated: {len(cleaned)} chars | "
                f"model={response.model} | "
                f"tokens={response.usage.get('total_tokens', '?')}"
            )

            return (cleaned,)

        except Exception as e:
            log_error(str(e))
            return (f"[Takuya H3 Error] {str(e)}",)
