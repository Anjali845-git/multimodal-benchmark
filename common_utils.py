"""
common_utils.py
================
The engine shared by all 6 model notebooks. Notebooks call exactly three
functions from here -- resolve_image_path(), run_inference(), log_run() --
with the same signatures as before, so NO notebook cell needs to change.

MERGE NOTE (this file): merged from an OLD version (crash-safe per-row
saving, status-aware resume, tolerant output parsing, skip-on-missing-image,
a verified Qwen adapter using qwen_vl_utils) and a NEW version (cleaner
adapter registry, word-boundary marker matching, repetition/Nepali-drift
detection). Every merge decision is commented at the point it was made.

WHAT THIS FILE DOES, IN ORDER, PER ROW:
  1. Resolve the image (if the mode needs one) from local disk -- never
     downloads.
  2. Build the frozen prompt for this (language, mode) from benchmark_config,
     falling back text_image -> text_only if no image actually resolved.
  3. Call the model via the adapter registered for cfg.MODEL_FAMILY.
  4. Parse the raw output into a headline + a summary (tolerant to markdown,
     English labels, and filler text from weaker models).
  5. Run free, local, deterministic quality checks (script-level language
     check, marker-based drift, truncation, repetition, Nepali drift) --
     cheap, no API/GPU calls, results recorded as columns, never hidden.
  6. Append the row to CSV immediately (crash-safe). Resumable: rerunning
     skips rows that already have a real (done) result for this mode.
"""

import csv
import datetime
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import transformers
from PIL import Image, UnidentifiedImageError

# ============================================================================
# LANGUAGE MARKERS -- same lists and same word-boundary matching logic as
# the generation pipeline's language_markers.py / validators.py, copied here
# so inference-side quality checks are judged the same way reference
# summaries were. Kept in sync manually.
# ============================================================================

BHOJPURI_TARGET_MARKERS = [
    "बा", "बानी", "रहल", "गइल", "भइल", "बाड़ें", "करेला", "कइले",
    "बाड़न", "पवलसि", "दिहलसि", "कहले", "जात बा", "होखे", "लसि",
    "आपन", "ह",
]
BHOJPURI_FOREIGN_MARKERS = [
    "है ", "थी ", "गया ", "किया ", "हूँ ", "रहा है", "गई थी", "को मानते",
]

# MAITHILI markers -- DRAFT, not native-reviewed (same status as the
# generation pipeline's language_markers.py). MAITHILI_MARKERS_REVIEWED
# below gates their use, independently of benchmark_config's
# MAITHILI_PROMPT_REVIEWED -- same review event, two independent flags,
# mirroring the generation pipeline's own two-gate discipline on purpose.
MAITHILI_TARGET_MARKERS = [
    "छी", "छथि", "अछि", "रहल छथि", "कहलनि", "गेलाह",
]
MAITHILI_FOREIGN_MARKERS = [
    "है ", "था ", "किया ", "गया ", "हूँ ",
]

# NEPALI markers -- DRAFT, not native-reviewed. Maithili is spoken across
# the India-Nepal border, so drift toward Nepali (a related but distinct
# language, also Devanagari) is a real and different failure mode from
# drift toward Hindi. Starting heuristic only -- spot-check, don't trust.
NEPALI_MARKERS_DRAFT = [
    "छ ", "छन् ", "गर्नुभयो", "भएको", "हुन्छ", "गरिएको",
]

# Reused for the raw "hindi_markers" diagnostic count column -- both
# languages' foreign-marker lists are Hindi-grammar markers, so union them
# rather than maintaining a third separate list.
_HINDI_MARKERS_FOR_COUNTING = sorted(set(BHOJPURI_FOREIGN_MARKERS) | set(MAITHILI_FOREIGN_MARKERS))

# Flip to True ONLY after a native speaker has reviewed and corrected
# MAITHILI_TARGET_MARKERS / MAITHILI_FOREIGN_MARKERS above (ideally
# calibrated against real output, per the generation pipeline's own
# validators.py precedent). See MaithiliMarkersNotReviewedError.
MAITHILI_MARKERS_REVIEWED = True


class MaithiliMarkersNotReviewedError(RuntimeError):
    """Raised when a Maithili row needs a marker-based language check but
    the marker lists have not yet been reviewed by a native speaker."""


def _marker_present(text: str, marker: str) -> bool:
    """Short markers (<=2 chars) use word-boundary matching so e.g. the
    Bhojpuri copula 'ह' doesn't spuriously match inside the Hindi word 'है'.
    Longer markers use plain substring matching."""
    if len(marker.strip()) <= 2:
        return re.search(rf"(?<![^\s।,.!?\"'()]){re.escape(marker)}(?![^\s।,.!?\"'()])", text) is not None
    return marker in text


def _get_markers(language: str):
    lang = language.strip().lower()
    if lang == "bhojpuri":
        return BHOJPURI_TARGET_MARKERS, BHOJPURI_FOREIGN_MARKERS
    if lang == "maithili":
        if not MAITHILI_MARKERS_REVIEWED:
            raise MaithiliMarkersNotReviewedError(
                "Maithili language markers are still a DRAFT placeholder "
                "(see common_utils.py). A native speaker must review and "
                "correct MAITHILI_TARGET_MARKERS / MAITHILI_FOREIGN_MARKERS, "
                "then set MAITHILI_MARKERS_REVIEWED = True before any "
                "Maithili row can be checked for language drift."
            )
        return MAITHILI_TARGET_MARKERS, MAITHILI_FOREIGN_MARKERS
    raise ValueError(f"Unsupported language: {language!r}")


def check_language_drift(text: str, language: str) -> str:
    """Returns 'OK' or 'DRIFT' -- flags drift only if a foreign marker is
    present AND no target marker at all (anti-false-positive rule: a single
    Hindi-ish word amid strong target-language morphology is normal
    code-mixing, not drift)."""
    target, foreign = _get_markers(language)
    has_target = any(_marker_present(text, m) for m in target)
    has_foreign = any(_marker_present(text, m) for m in foreign)
    return "DRIFT" if (has_foreign and not has_target) else "OK"


def count_nepali_markers(text: str, language: str) -> int:
    if language.strip().lower() != "maithili":
        return 0
    return sum(1 for m in NEPALI_MARKERS_DRAFT if m in text)


def marker_counts(text: str) -> dict:
    """Raw substring counts (not the word-boundary-precise drift check --
    this is a cheap, always-computed diagnostic for manual triage, restored
    from OLD). Computed for every row regardless of the row's own language,
    since a Hindi marker showing up in Bhojpuri output is itself signal."""
    text = text or ""
    return {
        "hindi_markers": sum(text.count(m) for m in _HINDI_MARKERS_FOR_COUNTING),
        "maithili_markers": sum(text.count(m) for m in MAITHILI_TARGET_MARKERS),
        "bhojpuri_markers": sum(text.count(m) for m in BHOJPURI_TARGET_MARKERS),
    }


# ============================================================================
# Script-level language check (restored from OLD) -- catches English
# leakage automatically. Complements, doesn't replace, the marker-based
# drift check above: script-level catches "wrong script entirely,"
# marker-based catches "right script, wrong language (Hindi)."
# ============================================================================

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language_issues(text: str) -> str:
    """Returns one of: EMPTY_OUTPUT / NO_SCRIPT_DETECTED / ENGLISH_LEAKAGE /
    NON_DEVANAGARI_OUTPUT / OK."""
    if not text or not text.strip():
        return "EMPTY_OUTPUT"
    devanagari_chars = len(_DEVANAGARI_RE.findall(text))
    latin_chars = len(_LATIN_RE.findall(text))
    total = devanagari_chars + latin_chars
    if total == 0:
        return "NO_SCRIPT_DETECTED"
    latin_ratio = latin_chars / total
    if latin_ratio > 0.5:
        return "ENGLISH_LEAKAGE"
    if devanagari_chars == 0:
        return "NON_DEVANAGARI_OUTPUT"
    return "OK"


# ============================================================================
# Truncation + repetition checks -- free, local, no model/tokenizer call.
# truncation uses n_new_tokens as returned directly by the adapter (from
# NEW -- cleaner than OLD's approach, which needed a separate tokenizer
# call on the decoded text).
# ============================================================================

_SENTENCE_TERMINALS = ("।", ".", "!", "?")


def check_truncation(raw_text: str, n_new_tokens: int, max_new_tokens: int) -> str:
    """'yes' if generation likely got cut off: either it used the entire
    token budget, or the text doesn't end on a sentence boundary."""
    if n_new_tokens >= max_new_tokens:
        return "yes"
    stripped = raw_text.strip()
    if not stripped:
        return "yes"
    return "no" if stripped.endswith(_SENTENCE_TERMINALS) else "yes"


def check_repetition(text: str, ngram_size: int = 4, max_repeats: int = 3) -> str:
    """'yes' if any ngram_size-word phrase repeats max_repeats+ times --
    catches the decoding-loop collapse smaller open-source VLMs are prone to."""
    words = text.split()
    if len(words) < ngram_size * max_repeats:
        return "no"
    seen = {}
    for i in range(len(words) - ngram_size + 1):
        gram = " ".join(words[i:i + ngram_size])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= max_repeats:
            return "yes"
    return "no"


# ============================================================================
# Output parsing -- MERGED: matches NEW's Devanagari शीर्षक:/सारांश: labels
# (accepting both ':' and '：') AND OLD's tolerant English Headline:/Summary:
# labels (weaker models emit English labels or markdown). Strips markdown
# bold, leading filler ("Sure,", "Okay,", "Here is...:"), and stray quotes
# before extracting -- from OLD. Never raises; raw text always preserved.
# ============================================================================

_LEADING_FILLER_RE = re.compile(
    r"^(sure,?|okay,?|here(?:'s| is)\b.*?:|certainly,?)\s*",
    flags=re.IGNORECASE,
)

_HEADLINE_RE = re.compile(
    r"(?:शीर्षक|headline)\s*[:：]\s*(.+?)(?=\n\s*(?:सारांश|summary)\s*[:：]|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_SUMMARY_RE = re.compile(r"(?:सारांश|summary)\s*[:：]\s*(.*)", re.IGNORECASE | re.DOTALL)


def _clean_field(s: str) -> str:
    s = (s or "").strip()
    s = _LEADING_FILLER_RE.sub("", s).strip()
    s = s.strip("*").strip()   # **Headline:** style bolding
    s = s.strip('"').strip("'").strip()
    return s


def parse_model_output(raw_text: str) -> dict:
    """Returns {'headline': str, 'summary': str, 'parse_status': str}.
    parse_status is 'ok' only if BOTH fields were found and non-empty;
    otherwise 'parse_failed' -- raw_output always preserves the full text
    separately so nothing generated is ever silently lost."""
    text = (raw_text or "").strip().replace("**", "")

    h_match = _HEADLINE_RE.search(text)
    s_match = _SUMMARY_RE.search(text)

    headline = _clean_field(h_match.group(1)) if h_match else ""
    summary = _clean_field(s_match.group(1)) if s_match else ""

    status = "ok" if (headline and summary) else "parse_failed"
    return {"headline": headline, "summary": summary, "parse_status": status}


# ============================================================================
# Image resolution -- SAME signature notebooks already call.
# ============================================================================


def resolve_image_path(image_path: Optional[str], cfg_module) -> Optional[str]:
    """Resolution order: the CSV's own image_path first (full path, then
    basename), then each of cfg.IMAGE_DIR_CANDIDATES/{basename}. Returns
    None if nothing resolves. Never raises. Never touches the network."""
    if image_path is None:
        return None
    if isinstance(image_path, float) and pd.isna(image_path):
        return None
    image_path = str(image_path).strip()
    if not image_path:
        return None

    if os.path.isfile(image_path):
        return image_path

    basename = os.path.basename(image_path)
    for d in getattr(cfg_module, "IMAGE_DIR_CANDIDATES", []):
        candidate = Path(d) / basename
        if candidate.is_file():
            return str(candidate)
    return None


def load_image(path: Optional[str]) -> Optional[Image.Image]:
    """Loads + validates an image file. Returns None (never raises) if the
    path is missing or the file is corrupt -- caller falls back to a
    text-only-equivalent handling for that row."""
    if not path:
        return None
    try:
        img = Image.open(path)
        img.load()  # force full decode -- catches truncated/corrupt files
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img
    except (UnidentifiedImageError, OSError):
        return None


# ============================================================================
# COMPATIBILITY WRAPPERS -- build_messages() / build_inputs()
# ----------------------------------------------------------------------------
# These two functions existed in OLD's common_utils.py and are still called
# directly by the (unchanged) notebooks -- e.g. a debug cell that builds
# messages, then inputs, then inspects them before calling .generate(). The
# merge folded message-building and input-building INTO the adapter
# functions below (run_inference never needs them as separate steps), which
# silently dropped this public two-step API. Restoring them here as thin
# wrappers over the merged file's own building blocks -- get_prompt() for
# the text, resolve_image_path()/load_image() already handle the image side
# in run_inference, but build_messages() takes an already-resolved image
# path directly (same as OLD) since that's what these debug-style notebook
# cells pass in. No adapter, prompt, generation-config, or parsing logic
# changes here -- this only reconstructs the pre-merge call shape.
#
# Signatures are IDENTICAL to OLD's common_utils.py on purpose:
#   build_messages(mode, article_text, image_path, language, cfg, prompt_variant=None)
#   build_inputs(processor, messages, mode, cfg)
# `prompt_variant` is accepted for signature compatibility but ignored --
# the merged benchmark_config.py has no PROMPT_VARIANTS/A-B-C mechanism
# (that comparison was already concluded and frozen out before the merge).
# ============================================================================


def build_messages(mode, article_text, image_path, language, cfg, prompt_variant=None):
    """Thin compatibility wrapper. Builds the same {"role"/"content"}
    message list the adapters build internally, using cfg.get_prompt() for
    the frozen instruction text -- no prompt wording is duplicated here."""
    image = load_image(image_path) if (mode in ("image_only", "text_image") and image_path) else None

    prompt_text = cfg.get_prompt(
        language, mode, article_text=article_text if mode != "image_only" else ""
    )

    content = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt_text})

    return [{"role": "user", "content": content}]


def build_inputs(processor, messages, mode, cfg):
    """Thin compatibility wrapper. Turns a build_messages() result into
    model input tensors, using the same apply_chat_template() pattern the
    adapters use. For MODEL_FAMILY == 'qwen2_5_vl' this goes through
    qwen_vl_utils.process_vision_info(), matching the dedicated Qwen
    adapter exactly -- do not swap this for a plain processor(images=...)
    call for Qwen, same caution as in the adapter itself."""
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    has_image = any(
        block.get("type") == "image" for msg in messages for block in msg.get("content", [])
        if isinstance(block, dict)
    )

    if cfg.MODEL_FAMILY == "qwen2_5_vl" and has_image:
        from qwen_vl_utils import process_vision_info
        image_inputs, video_inputs = process_vision_info(messages)
        return processor(
            text=[chat_text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        )

    if not has_image:
        return processor(text=[chat_text], return_tensors="pt", padding=True)

    images = [block["image"] for msg in messages for block in msg.get("content", [])
              if isinstance(block, dict) and block.get("type") == "image"]
    processor_kwargs = cfg.MODELS[cfg.ACTIVE_MODEL].get("processor_kwargs", {})
    return processor(text=[chat_text], images=images, return_tensors="pt", **processor_kwargs)


# ============================================================================
# MODEL ADAPTERS -- the ONE place that knows how to call each model family's
# .generate(). Everything else in this file is model-agnostic. Adapter
# signature: (model, processor, image, prompt_text, generation_config,
# processor_kwargs) -> (raw_text, n_new_tokens).
# ============================================================================


def _qwen2_5_vl_adapter(model, processor, image, prompt_text, generation_config, processor_kwargs=None):
    """Qwen2.5-VL, using qwen_vl_utils.process_vision_info -- the verified
    working path from this project's own Qwen notebook. Restored from OLD:
    do NOT regress this to a plain processor(images=[image]) call, which
    bypasses qwen_vl_utils and was never verified to build correct inputs."""
    from qwen_vl_utils import process_vision_info  # pip install qwen-vl-utils

    content = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]

    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if image is not None:
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[chat_text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        )
    else:
        inputs = processor(text=[chat_text], return_tensors="pt", padding=True)

    inputs = inputs.to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_config)

    input_len = inputs["input_ids"].shape[1]
    new_tokens = output_ids[:, input_len:]
    n_new_tokens = new_tokens.shape[1]
    raw_text = processor.batch_decode(
        new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    return raw_text, n_new_tokens


def _chat_template_adapter(model, processor, image, prompt_text, generation_config, processor_kwargs=None):
    """Generic modern HF VLM pattern (apply_chat_template + processor(text,
    images)), intended for LLaVA-NeXT and IDEFICS2. VERIFY PER MODEL before
    trusting: IDEFICS2's do_image_splitting and image list-nesting, and
    LLaVA-NeXT's text_only support, both need a one-time live check (see
    checklist). processor_kwargs comes from benchmark_config.MODELS[...]
    ["processor_kwargs"] -- use it for model-specific processor args instead
    of hardcoding them here and silently affecting every model that shares
    this adapter."""
    processor_kwargs = processor_kwargs or {}

    content = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]

    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[chat_text],
        images=[image] if image is not None else None,
        return_tensors="pt",
        **processor_kwargs,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_config)

    input_len = inputs["input_ids"].shape[1]
    new_tokens = output_ids[:, input_len:]
    n_new_tokens = new_tokens.shape[1]
    raw_text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    return raw_text, n_new_tokens


def _instructblip_style_adapter(model, processor, image, prompt_text, generation_config, processor_kwargs=None):
    """InstructBLIP (Salesforce/instructblip-flan-t5-xl): no chat template,
    just processor(images=, text=).

    Two confirmed fixes baked in:
    1. flan-t5 is encoder-decoder: generate() returns ONLY the newly
       generated tokens (input is consumed by the encoder, never appears
       in the output). Do not slice off input_len -- that pattern is for
       decoder-only models (LLaVA/Mistral) and silently eats real output
       here.
    2. text_image mode's article text can run to 1900-3000+ tokens, but
       flan-t5's position embeddings max out at 512. Without truncation,
       generate() crashes with a tensor size mismatch. truncation=True,
       max_length=512 caps the text input safely; this only affects
       text_image mode in practice since image_only prompts are already
       well under 512 tokens.
    """
    processor_kwargs = processor_kwargs or {}

    inputs = processor(
        images=image,
        text=prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        **processor_kwargs,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_config)

    n_new_tokens = output_ids.shape[1]
    raw_text = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

    return raw_text, n_new_tokens


# ============================================================================
# InternVL2.5 image preprocessing -- InternVL ships NO AutoProcessor. This is
# OpenGVLab's own published preprocessing recipe (dynamic tiling), copied
# here because model.chat() expects a pixel_values tensor built exactly this
# way, not a raw PIL image.
# ============================================================================

import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _internvl_build_transform(input_size=448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _internvl_find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _internvl_dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = _internvl_find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks

    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)

    return processed_images


def _internvl_load_pixel_values(pil_image, input_size=448, max_num=12):
    transform = _internvl_build_transform(input_size=input_size)
    images = _internvl_dynamic_preprocess(
        pil_image, image_size=input_size, use_thumbnail=True, max_num=max_num
    )
    pixel_values_list = [transform(img) for img in images]
    return torch.stack(pixel_values_list)


# ============================================================================
# InternVL2.5 / MiniCPM-V style adapter -- custom .chat() method, not a
# standard HF processor + generate() call.
# ============================================================================
def _custom_chat_method_adapter(model, processor, image, prompt_text, generation_config, processor_kwargs=None):
    """
    InternVL2.5: no HF processor, no chat_template, no generate() called
    directly. The model (loaded with trust_remote_code=True) exposes its
    own model.chat(tokenizer, pixel_values, question, generation_config,
    history=None, return_history=False) method.
    NOTE: the `processor` argument here is actually the TOKENIZER -- kept
    named `processor` only so run_inference()'s call signature stays
    uniform across every adapter. Do not let the naming confuse you.
    Unlike InstructBLIP, InternVL is token-interleaved (an <image>
    placeholder lives inside the text), so text_only is a real, valid
    mode: pass pixel_values=None and a question with no <image> tag.
    """
    tokenizer = processor
    processor_kwargs = processor_kwargs or {}
    if image is not None:
        pixel_values = _internvl_load_pixel_values(image, **processor_kwargs).to(
            model.device, dtype=torch.float16
        )
        question = f"<image>\n{prompt_text}"
    else:
        pixel_values = None
        question = prompt_text
    gen_cfg = dict(generation_config)  # model.chat() wants a plain dict
    gen_cfg.pop("use_cache", None)  # InternVL's chat()/generate() sets this internally;
                                     # passing it again causes "multiple values for
                                     # keyword argument 'use_cache'"
    with torch.no_grad():
        raw_text = model.chat(
            tokenizer,
            pixel_values,
            question,
            gen_cfg,
            history=None,
            return_history=False,
        )
    n_new_tokens = len(tokenizer(raw_text, add_special_tokens=False)["input_ids"])
    return raw_text.strip(), n_new_tokens


def _minicpm_chat_adapter(model, processor, image, prompt_text, generation_config, processor_kwargs=None):
    """
    MiniCPM-V-2.6: custom .chat() method, DIFFERENT call shape from
    InternVL's. `processor` here is actually the TOKENIZER (same naming
    convention used for InternVL's adapter, kept for call-signature
    uniformity across all adapters -- do not let the name confuse you).
    API: model.chat(image=None, msgs=[{'role': 'user', 'content': [...]}],
    tokenizer=tokenizer, sampling=<bool>, **kwargs). Both image and text
    live inside msgs[0]['content'] as a list mixing a PIL Image object
    with a plain string -- NOT passed via the top-level image= kwarg,
    which is legacy/deprecated and should always stay None.
    """
    tokenizer = processor
    processor_kwargs = processor_kwargs or {}
    content = []
    if image is not None:
        content.append(image)
    content.append(prompt_text)
    msgs = [{"role": "user", "content": content}]
    gen_kwargs = dict(generation_config)
    gen_kwargs.pop("use_cache", None)  # same duplicate-kwarg risk as InternVL
    do_sample = gen_kwargs.pop("do_sample", False)
    with torch.no_grad():
        raw_text = model.chat(
            image=None,
            msgs=msgs,
            tokenizer=tokenizer,
            sampling=do_sample,
            **gen_kwargs,
        )
    n_new_tokens = len(tokenizer(raw_text, add_special_tokens=False)["input_ids"])
    return raw_text.strip(), n_new_tokens


MODEL_ADAPTERS = {
    "chat_template": _chat_template_adapter,
    "instructblip_style": _instructblip_style_adapter,
    "custom_chat_method": _custom_chat_method_adapter,
    "minicpm_chat": _minicpm_chat_adapter,
}
# ===========================================
# Per-article error logs + reproducibility log (restored from OLD)
# ============================================================================


def log_error(cfg_module, article_id, mode, exc):
    cfg_module.ERROR_LOG_DIR.mkdir(parents=True, exist_ok=True)
    fname = cfg_module.ERROR_LOG_DIR / f"{mode}_{article_id}.log"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"article_id: {article_id}\nmode: {mode}\n\n")
        f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def log_run(cfg_module, mode: str, extra: Optional[dict] = None):
    """SAME signature notebooks already call. Writes a small JSON record of
    what ran so you can tell, weeks later, exactly what produced a file."""
    cfg_module.LOG_DIR.mkdir(parents=True, exist_ok=True)
    info = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "model_id": cfg_module.MODEL_ID,
        "model_family": cfg_module.MODEL_FAMILY,
        "mode": mode,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "python_version": sys.version.split()[0],
        "generation_config": cfg_module.GENERATION_CONFIG,
        "prompt_version": cfg_module.PROMPT_VERSION,
        "random_seed": cfg_module.RANDOM_SEED,
        "dataset_path": str(cfg_module.DATASET_PATH),
    }
    if extra:
        info.update(extra)

    fname = cfg_module.get_log_path() / f"run_{mode}_{info['timestamp'].replace(':', '-')}.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"[log] run metadata saved -> {fname}")
    return fname


# ============================================================================
# Crash-safe incremental saving (restored from OLD) -- appends one row at a
# time with utf-8-sig, instead of NEW's rebuild-the-whole-DataFrame-every-N-
# rows approach (loses up to N rows on a hard crash; O(n^2) on ~16k rows).
# ============================================================================

OUTPUT_COLUMNS = None  # set lazily from cfg_module.OUTPUT_COLUMNS in run_inference


def append_row(output_path: Path, row: dict, columns):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists()
    with open(output_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in columns})


# Statuses that mean "this row is truly finished, do not regenerate it."
# Everything else (skipped / blocked_pending_review / exception) is always
# retried on the next run -- restored from OLD's real bug fix: a naive
# "any row present = done" resume logic will never retry a row that failed
# only because of a since-fixed bug (missing dependency, image not found yet).
DONE_STATUSES = {"ok", "parse_failed", "not_applicable"}


def _resume_state(output_path: Path, current_ids, columns):
    """Loads any existing output, computes which article_ids are truly done,
    and purges stale (not-done) rows for anything about to be retried so a
    fresh result never gets appended as a duplicate line."""
    if not output_path.exists():
        return set()
    try:
        existing = pd.read_csv(output_path, dtype=str).fillna("")
    except Exception:
        return set()  # unreadable/malformed -- let it be rebuilt row by row below

    if "parse_status" not in existing.columns:
        return set(existing["article_id"].astype(str))  # old-format file, no status column

    done_ids = set(existing.loc[existing["parse_status"].isin(DONE_STATUSES), "article_id"].astype(str))
    to_retry = set(str(a) for a in current_ids) - done_ids

    before = len(existing)
    existing = existing[~existing["article_id"].astype(str).isin(to_retry)]
    if len(existing) != before:
        existing.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"[cleanup] removed {before - len(existing)} stale row(s) for article(s) being retried.")

    return done_ids


# ============================================================================
# Main entry point -- SAME signature notebooks already call.
# ============================================================================

SUPPORTED_LANGUAGES = ("bhojpuri", "maithili")


def run_inference(df: pd.DataFrame, mode: str, model, processor, cfg_module, tqdm_fn=None):
    """
    Runs inference for every row in df under the given mode
    ('text_only' | 'image_only' | 'text_image'), writes results to
    cfg_module.get_output_path(mode), and returns that path.

    Resumable: only 'ok' / 'parse_failed' / 'not_applicable' rows count as
    done. 'skipped' (e.g. image not found yet), 'blocked_pending_review'
    (Maithili gate), and 'exception' rows are always retried on a later run.

    Row-level failures never kill the whole run -- one bad row is logged
    and skipped, same discipline as the generation pipeline's claude_client.py.
    """
    active = cfg_module.MODELS[cfg_module.ACTIVE_MODEL]
    family = active["family"]
    supports_text_only = active.get("supports_text_only", True)
    processor_kwargs = active.get("processor_kwargs", {})

    adapter = MODEL_ADAPTERS.get(family)
    if adapter is None:
        raise ValueError(
            f"No adapter registered for family={family!r}. Known families: {list(MODEL_ADAPTERS.keys())}"
        )

    columns = cfg_module.OUTPUT_COLUMNS
    output_path = cfg_module.get_output_path(mode)

    current_ids = df["article_id"].astype(str) if "article_id" in df.columns else []
    done_ids = _resume_state(output_path, current_ids, columns)
    if done_ids:
        print(f"[resume] {len(done_ids)} article(s) already done for mode={mode} -- skipping them.")

    max_new = cfg_module.GENERATION_CONFIG.get("max_new_tokens", 0)

    iterator = df.iterrows()
    if tqdm_fn is not None:
        iterator = tqdm_fn(iterator, total=len(df))

    n_ok, n_parse_failed, n_skipped, n_error, n_blocked, n_na = 0, 0, 0, 0, 0, 0
    n_done_this_run = 0

    for _, row in iterator:
        article_id = str(row.get("article_id", ""))
        if article_id in done_ids:
            continue

        language = str(row.get("article_language", "")).strip().lower()
        base_row = {
            "article_id": article_id,
            "article_language": row.get("article_language", ""),
            "mode": mode,
            "model_id": cfg_module.MODEL_ID,
            "model_family": family,
            "prompt_version": cfg_module.PROMPT_VERSION,
            "gold_headline": row.get("article_headline", ""),
            "gold_summary": row.get("summary", ""),
            "image_path": row.get("image_path", ""),
            "article_text": row.get("article_text", ""),
            "generated_at": pd.Timestamp.utcnow().isoformat(),
        }

        if language not in SUPPORTED_LANGUAGES:
            n_skipped += 1
            continue  # never fold an unrecognized/mixed language into either bucket

        # ---- Maithili gate: check BOTH independent review flags before
        # attempting anything, to avoid spamming one exception row per
        # Maithili article. Rows are NOT marked done -- they'll be picked
        # up automatically once both flags flip to True. ----
        if language == "maithili" and (
            not getattr(cfg_module, "MAITHILI_PROMPT_REVIEWED", False)
            or not MAITHILI_MARKERS_REVIEWED
        ):
            n_blocked += 1
            append_row(output_path, {
                **base_row,
                "modality_used": "", "generated_headline": "", "generated_summary": "",
                "image_status": "n/a", "parse_status": "blocked_pending_review",
                "language_flag": "", "drift_flag": "", "truncation_flag": "", "repetition_flag": "",
                "hindi_markers": "", "maithili_markers": "", "bhojpuri_markers": "",
                "nepali_marker_count": "", "n_new_tokens": "",
                "error": "Maithili prompt/markers not yet native-speaker reviewed.",
                "raw_output": "",
            }, columns)
            continue

        # ---- InstructBLIP-style architectural limitation: no text_only
        # mode. Recorded as N/A, not a failure -- and this counts as done. ----
        if mode == "text_only" and not supports_text_only:
            n_na += 1
            append_row(output_path, {
                **base_row,
                "modality_used": "text_only", "generated_headline": "", "generated_summary": "",
                "image_status": "n/a", "parse_status": "not_applicable",
                "language_flag": "", "drift_flag": "", "truncation_flag": "", "repetition_flag": "",
                "hindi_markers": "", "maithili_markers": "", "bhojpuri_markers": "",
                "nepali_marker_count": "", "n_new_tokens": "",
                "error": "ARCHITECTURAL: this model has no supported text_only path (see benchmark_config.MODELS).",
                "raw_output": "",
            }, columns)
            continue

        image_status = "n/a"  # initialized before the try block so the
                               # except handler can always reference it safely
        try:
            article_text = str(row.get("article_text", ""))

            # ---- image resolution ----
            image = None
            if mode in ("image_only", "text_image"):
                resolved = resolve_image_path(row.get("image_path"), cfg_module)
                image = load_image(resolved)
                image_status = "used" if image is not None else ("unreadable" if resolved else "absent")

            # ---- FIX (was NEW's regression): image_only with no usable
            # image must NOT call the model at all -- skip and retry later,
            # rather than silently generating from a caption-less prompt. ----
            if mode == "image_only" and image is None:
                n_skipped += 1
                append_row(output_path, {
                    **base_row,
                    "modality_used": "image_only", "generated_headline": "", "generated_summary": "",
                    "image_status": image_status, "parse_status": "skipped",
                    "language_flag": "", "drift_flag": "", "truncation_flag": "", "repetition_flag": "",
                    "hindi_markers": "", "maithili_markers": "", "bhojpuri_markers": "",
                    "nepali_marker_count": "", "n_new_tokens": "",
                    "error": "IMAGE_NOT_FOUND" if image_status == "absent" else "IMAGE_UNREADABLE",
                    "raw_output": "",
                }, columns)
                continue

            # ---- FIX (was NEW's regression): text_image with no usable
            # image falls back to the text_only prompt/behavior, and the
            # actually-used modality is recorded so this is never confused
            # with a row that really had an image. ----
            prompt_mode = "text_only" if (mode == "text_image" and image is None) else mode
            modality_used = prompt_mode if mode != "image_only" else "image_only"

            prompt_text = cfg_module.get_prompt(
                language, prompt_mode, article_text=article_text if prompt_mode != "image_only" else ""
            )

            raw_text, n_new_tokens = adapter(
                model, processor, image, prompt_text, cfg_module.GENERATION_CONFIG, processor_kwargs
            )

            parsed = parse_model_output(raw_text)
            prompt_variant_used = "native"

            # ---- English-instruction fallback (new, minimal addition) ----
            # Retries ONCE, only on a primary parse failure, using the same
            # adapter/generation-config/parser. Never fires if the native
            # prompt already parsed 'ok'. Still gated for Maithili.
            if parsed["parse_status"] != "ok" and hasattr(cfg_module, "get_fallback_prompt_english"):
                fallback_prompt_text = cfg_module.get_fallback_prompt_english(
                    language, prompt_mode, article_text=article_text if prompt_mode != "image_only" else ""
                )
                fallback_raw_text, fallback_n_new_tokens = adapter(
                    model, processor, image, fallback_prompt_text, cfg_module.GENERATION_CONFIG, processor_kwargs
                )
                fallback_parsed = parse_model_output(fallback_raw_text)
                if fallback_parsed["parse_status"] == "ok":
                    raw_text, n_new_tokens = fallback_raw_text, fallback_n_new_tokens
                    parsed = fallback_parsed
                    prompt_variant_used = "english_fallback"

            combined = f"{parsed['headline']}\n{parsed['summary']}".strip()

            language_flag = detect_language_issues(combined)
            drift_flag = check_language_drift(combined, language) if combined else "OK"
            truncation_flag = check_truncation(raw_text, n_new_tokens, max_new)
            repetition_flag = check_repetition(raw_text)
            markers = marker_counts(combined)
            nepali_count = count_nepali_markers(combined, language)

            if parsed["parse_status"] == "ok":
                n_ok += 1
            else:
                n_parse_failed += 1

            append_row(output_path, {
                **base_row,
                "modality_used": modality_used,
                "prompt_variant_used": prompt_variant_used,
                "generated_headline": parsed["headline"],
                "generated_summary": parsed["summary"],
                "image_status": image_status,
                "parse_status": parsed["parse_status"],
                "language_flag": language_flag,
                "drift_flag": drift_flag,
                "truncation_flag": truncation_flag,
                "repetition_flag": repetition_flag,
                "hindi_markers": markers["hindi_markers"],
                "maithili_markers": markers["maithili_markers"],
                "bhojpuri_markers": markers["bhojpuri_markers"],
                "nepali_marker_count": nepali_count,
                "n_new_tokens": n_new_tokens,
                "error": "",
                "raw_output": raw_text,
            }, columns)

        except Exception as e:
            n_error += 1
            log_error(cfg_module, article_id, mode, e)
            append_row(output_path, {
                **base_row,
                "modality_used": "", "generated_headline": "", "generated_summary": "",
                "image_status": image_status,
                "parse_status": "exception",
                "language_flag": "", "drift_flag": "", "truncation_flag": "", "repetition_flag": "",
                "hindi_markers": "", "maithili_markers": "", "bhojpuri_markers": "",
                "nepali_marker_count": "", "n_new_tokens": "",
                "error": f"{type(e).__name__}: {e}",
                "raw_output": "",
            }, columns)

        n_done_this_run += 1
        if n_done_this_run % cfg_module.PROGRESS_LOG_EVERY_N_ROWS == 0:
            print(f"  ... {n_done_this_run} row(s) processed this run (mode={mode})")

    print(
        f"[done] mode={mode} | ok={n_ok} parse_failed={n_parse_failed} skipped={n_skipped} "
        f"blocked(maithili)={n_blocked} not_applicable={n_na} error={n_error} -> {output_path}"
    )
    return output_path