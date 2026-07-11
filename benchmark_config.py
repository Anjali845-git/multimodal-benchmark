"""
benchmark_config.py
====================
Single source of truth for the multimodal VLM inference benchmark.

Per the Frozen Protocol:
- Edit this file freely WHILE developing/piloting.
- Once you start the real benchmark runs, STOP touching it.
- Every notebook (text_only / image_only / text_image, every model) imports
  from here. Never duplicate these values inline in a notebook, and never
  hardcode a prompt/threshold/token-limit in common_utils.py.

MERGE NOTE (this file): this is the merged result of an OLD version (worked,
portable paths, MODELS registry, correct 512-token budget, but a weaker
English-language prompt) and a NEW version (stronger native-Devanagari
labeled prompts, but regressed to 220 tokens and hardcoded server paths).
Every merge decision is commented at the point it was made.

WHAT TO EDIT PER MODEL (only this one line, before running that model):
    ACTIVE_MODEL

WHAT NOT TO EDIT PER MODEL (the whole point of "frozen"):
    GENERATION_CONFIG, the prompt templates, RANDOM_SEED, the output schema.
    If a model needs different settings to "work better," that is a result
    to report, not a config tweak to hide it.
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS (restored from OLD -- portable, not hardcoded to one server)
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent

# Allow an env-var override so the same file works unchanged once you move
# from the 20-row pilot to the full dataset -- no per-model edits needed.
DATASET_PATH = Path(
    os.environ.get(
        "BENCHMARK_DATASET_PATH",
        str(PROJECT_ROOT / "datasets" / "pilot_200" / "pilot_Multimodal_100-100.csv"),
    )
)

# Candidate locations to search for images, in priority order.
# resolve_image_path() in common_utils.py tries these in order and uses
# whichever actually exists on disk. Anchored to PROJECT_ROOT/DATASET_PATH,
# never to the current working directory (NEW's regression -- a notebook's
# cwd is not reliably the project root).
IMAGE_DIR_CANDIDATES = [                        # outputs_pilot/images/<file>
    PROJECT_ROOT / "datasets" / "pilot_200" / "image_pilot_200",  # protocol-doc layout
    PROJECT_ROOT,
]

# ============================================================================
# MODEL REGISTRY (restored from OLD's MODELS/ACTIVE_MODEL pattern)
# ----------------------------------------------------------------------------
# "family" selects the adapter in common_utils.MODEL_ADAPTERS that knows how
# to call THIS model's .generate(). "supports_text_only" encodes the one
# real architectural fact from this project's own notes: InstructBLIP has no
# supported no-image path (Q-Former concatenates image query embeddings with
# text before the LM ever runs), so text_only for it is N/A, not a failure.
# "processor_kwargs" is an escape hatch for model-specific processor args
# (e.g. IDEFICS2's do_image_splitting) WITHOUT hardcoding them into the
# shared adapter and silently affecting every other model that uses it.
#
# HF IDs for IDEFICS2 / InstructBLIP / InternVL2.5 / MiniCPM-V are commonly
# used hub identifiers -- PROJECT_MASTER.md itself marks these as
# "unconfirmed" for several models, so CONFIRM against your own loading
# notebooks before relying on them.
# ============================================================================
MODELS = {
    "qwen2.5-vl-3b": {
        "hf_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "folder_name": "Qwen2.5-VL",
        "family": "qwen2_5_vl",
        "supports_text_only": True,
        "processor_kwargs": {},
    },
    "llava-next-7b": {
        "hf_id": "llava-hf/llava-v1.6-mistral-7b-hf",
        "folder_name": "LLaVA-NeXT",
        "family": "chat_template",  # verify text_only support live, see checklist
        "supports_text_only": True,
        "processor_kwargs": {},
    },
    "idefics2-8b": {
        "hf_id": "HuggingFaceM4/idefics2-8b",  # CONFIRM against your loading notebook
        "folder_name": "IDEFICS2",
        "family": "chat_template",
        "supports_text_only": True,
        # example escape hatch if your IDEFICS2 processor needs this -- leave
        # {} until you've confirmed live, then set e.g. {"do_image_splitting": False}
        "processor_kwargs": {},
    },
    "instructblip-flan-t5-xl": {
        "hf_id": "Salesforce/instructblip-flan-t5-xl",  # CONFIRM against your loading notebook
        "folder_name": "InstructBLIP",
        "family": "instructblip_style",  # placeholder -- raises until filled in
        "supports_text_only": False,  # architectural, see common_utils.py docstring
        "processor_kwargs": {},
    },
    "internvl2.5-4b": {
        "hf_id": "OpenGVLab/InternVL2_5-4B",  # CONFIRM against your loading notebook
        "folder_name": "InternVL2.5",
        # InternVL2.5 commonly exposes a custom .chat() method rather than a
        # plain apply_chat_template()+generate() call -- do NOT assume
        # "chat_template" works here until you've checked 50_internvl_loading.ipynb.
        "loader": "custom_chat_method",
        "family": "custom_chat_method",  # placeholder -- raises until filled in
        "supports_text_only": True,
        "processor_kwargs": {},
    },
    "minicpm-v-2.6": {
        "hf_id": "openbmb/MiniCPM-V-2_6",  # CONFIRM against your loading notebook
        "folder_name": "MiniCPM-V",
        # Same caution as InternVL2.5 -- MiniCPM-V also commonly uses a
        # custom .chat() method. Verify against 60_minicpm_loading.ipynb.
        "loader": "minicpm_chat",
        "family": "minicpm_chat",  # placeholder -- raises until filled in
        "supports_text_only": True,
        "processor_kwargs": {},
    },
}

ACTIVE_MODEL = "qwen2.5-vl-3b"


def _active_entry() -> dict:
    return MODELS[ACTIVE_MODEL]


MODEL_ID = _active_entry()["hf_id"]
MODEL_FOLDER = _active_entry()["folder_name"]
MODEL_FAMILY = _active_entry()["family"]
SUPPORTS_TEXT_ONLY = _active_entry()["supports_text_only"]
PROCESSOR_KWARGS = _active_entry()["processor_kwargs"]


def get_output_path(mode: str) -> Path:
    """mode in {'text_only', 'image_only', 'text_image'}. Filename is derived
    from DATASET_PATH's stem so this keeps working unchanged when you scale
    from the pilot to the full dataset."""
    assert mode in ("text_only", "image_only", "text_image"), f"bad mode: {mode}"
    p = PROJECT_ROOT / "models" / MODEL_FOLDER / "generated" / mode / f"{DATASET_PATH.stem}_predictions.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


LOG_DIR = PROJECT_ROOT / "models" / MODEL_FOLDER / "logs"
ERROR_LOG_DIR = LOG_DIR / "errors"


def get_log_path() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR


# ============================================================================
# MODEL LOADING POLICY (restored from OLD -- this is the frozen environment
# decision from PROJECT_MASTER.md: bitsandbytes is broken at the system
# level, so NO 4-bit quantization anywhere in this project.)
# ============================================================================
TORCH_DTYPE = "float16"   # torch.float16
DEVICE_MAP = "auto"
USE_4BIT = False          # do not flip -- see PROJECT_MASTER.md Environment section

# ============================================================================
# GENERATION CONFIG (Freeze -- identical across all models/modes)
# ----------------------------------------------------------------------------
# max_new_tokens was 192 in v1, which truncated Devanagari summaries
# mid-sentence: Devanagari tokenizes to MANY more tokens per word than Latin
# text. NEW's benchmark_config.py regressed this back down to 220 -- do not
# repeat that. 512 (restored from OLD) is the verified, documented value.
# Greedy + single-beam so results are deterministic and reproducible across
# every model and modality. If (and only if) you ever see a model repeat
# itself in a loop, add "repetition_penalty" here for ALL models at once,
# never for one -- otherwise the comparison stops being fair.
# ============================================================================
GENERATION_CONFIG = {
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 512,
    "use_cache": True,
}

RANDOM_SEED = 42

# How often run_inference() prints a progress line. Saving itself is now
# per-row (crash-safe, see common_utils.py) -- this is just for console
# visibility, not a checkpoint boundary anymore.
PROGRESS_LOG_EVERY_N_ROWS = 10

# ============================================================================
# PROMPTS (Freeze -- one per (language, mode))
# ----------------------------------------------------------------------------
# Base structure kept from NEW: prompts written IN the target language
# itself (not English-about-Devanagari like OLD), with a labeled
# शीर्षक:/सारांश: output format for reliable parsing.
#
# Strengthened per this merge with what NEW was missing:
#   - an explicit "finish every sentence, never stop mid-sentence" line
#     (this project's own documented fix for truncation artifacts);
#   - an explicit "no Hindi words or grammar" line (not just "pure X");
#   - an explicit grounding line ("do not add facts not in the article").
# NOT added: the generation pipeline's D2 "grounded salience" framing --
# that rule governs how SILVER REFERENCE summaries were written by Claude.
# Here we are testing whether a VLM can use an image at all; constraining
# it the same way would bias the very question this benchmark asks.
# ============================================================================
PROMPT_VERSION = "inference-v2"

PROMPTS_BHOJPURI = {
    "text_only": (
        "नीचे एगो भोजपुरी समाचार लेख के पाठ बा। एकरा ध्यान से पढ़ के, खाली एह लेख में "
        "लिखल तथ्य के आधार पर:\n"
        "1) एगो छोट, तथ्यात्मक शीर्षक लिखीं (एक पंक्ति में)\n"
        "2) 2-4 पूरा वाक्य के सारांश लिखीं\n\n"
        "सख्त नियम:\n"
        "- खाली शुद्ध भोजपुरी में लिखीं। हिंदी के कवनो शब्द भा व्याकरण इस्तेमाल मत करीं।\n"
        "- हर वाक्य पूरा तरीका से खतम करीं -- कवनो वाक्य बीच में मत छोड़ीं।\n"
        "- लेख में नइखे लिखल अइसन कवनो नाम, संख्या, तारीख, जगह, भा घटना मत जोड़ीं।\n\n"
        "जवाब ठीक एह प्रारूप में दीं, आउर कुछ मत लिखीं:\n"
        "शीर्षक: <इहाँ शीर्षक>\n"
        "सारांश: <इहाँ सारांश>\n\n"
        "लेख:\n{article_text}"
    ),
    "image_only": (
        "नीचे एगो भोजपुरी समाचार के तस्वीर बा (कवनो लेख के पाठ नइखे दिहल गइल)। तस्वीर देख के:\n"
        "1) एगो संभावित छोट शीर्षक लिखीं (एक पंक्ति में)\n"
        "2) 2-4 पूरा वाक्य के संभावित सारांश लिखीं\n\n"
        "सख्त नियम:\n"
        "- खाली शुद्ध भोजपुरी में लिखीं। हिंदी के कवनो शब्द भा व्याकरण इस्तेमाल मत करीं।\n"
        "- हर वाक्य पूरा तरीका से खतम करीं -- कवनो वाक्य बीच में मत छोड़ीं।\n\n"
        "जवाब ठीक एह प्रारूप में दीं, आउर कुछ मत लिखीं:\n"
        "शीर्षक: <इहाँ शीर्षक>\n"
        "सारांश: <इहाँ सारांश>"
    ),
    "text_image": (
        "नीचे एगो भोजपुरी समाचार लेख के पाठ आ ओकर तस्वीर बा। दुनू के इस्तेमाल क के:\n"
        "1) एगो छोट, तथ्यात्मक शीर्षक लिखीं (एक पंक्ति में)\n"
        "2) 2-4 पूरा वाक्य के सारांश लिखीं\n\n"
        "सख्त नियम:\n"
        "- खाली शुद्ध भोजपुरी में लिखीं। हिंदी के कवनो शब्द भा व्याकरण इस्तेमाल मत करीं।\n"
        "- हर वाक्य पूरा तरीका से खतम करीं -- कवनो वाक्य बीच में मत छोड़ीं।\n"
        "- लेख में नइखे लिखल अइसन कवनो नाम, संख्या, तारीख, जगह, भा घटना मत जोड़ीं।\n\n"
        "जवाब ठीक एह प्रारूप में दीं, आउर कुछ मत लिखीं:\n"
        "शीर्षक: <इहाँ शीर्षक>\n"
        "सारांश: <इहाँ सारांश>\n\n"
        "लेख:\n{article_text}"
    ),
}

# ----------------------------------------------------------------------------
# MAITHILI -- DRAFT, UNREVIEWED. Structurally parallel to the Bhojpuri
# prompts above but independently authored (not a find-and-replace), same
# discipline as the generation pipeline's prompts.py. No "[DRAFT]" bracket
# text is embedded in the strings themselves (rule: a draft is gated by a
# flag, never shipped as live prompt text) -- gating happens in
# MAITHILI_PROMPT_REVIEWED / get_prompt() below.
#
# MUST be reviewed and corrected by a native Maithili speaker before
# MAITHILI_PROMPT_REVIEWED is flipped to True. Do not flip the flag without
# doing the actual review -- that defeats the entire point of the gate.
# ----------------------------------------------------------------------------
_PROMPTS_MAITHILI_DRAFT = {
    "text_only": (
        "नीचाँ एकटा मैथिली समाचार लेखक पाठ अछि। एकरा ध्यान सँ पढ़ि कऽ, केवल एहि लेख मे "
        "लिखल तथ्यक आधार पर:\n"
        "1) एकटा छोट, तथ्यात्मक शीर्षक लिखू (एक पंक्ति मे)\n"
        "2) 2-4 पूर्ण वाक्यक सारांश लिखू\n\n"
        "सख्त नियम:\n"
        "- केवल शुद्ध मैथिली मे लिखू। हिंदीक कोनो शब्द भा व्याकरण प्रयोग नहि करू।\n"
        "- हर वाक्य पूर्ण रूपेँ समाप्त करू -- कोनो वाक्य बीच मे नहि छोड़ू।\n"
        "- लेख मे नहि लिखल अछि एहन कोनो नाम, संख्या, तिथि, स्थान, भा घटना नहि जोड़ू।\n\n"
        "उत्तर ठीक एहि प्रारूप मे दिअ, आर किछु नहि:\n"
        "शीर्षक: <एतय शीर्षक>\n"
        "सारांश: <एतय सारांश>\n\n"
        "लेख:\n{article_text}"
    ),
    "image_only": (
        "नीचाँ एकटा मैथिली समाचारक तस्वीर अछि (कोनो लेखक पाठ नहि देल गेल अछि)। तस्वीर देखि कऽ:\n"
        "1) एकटा संभावित छोट शीर्षक लिखू\n"
        "2) 2-4 पूर्ण वाक्यक संभावित सारांश लिखू\n\n"
        "सख्त नियम:\n"
        "- केवल शुद्ध मैथिली मे लिखू। हिंदीक कोनो शब्द भा व्याकरण प्रयोग नहि करू।\n"
        "- हर वाक्य पूर्ण रूपेँ समाप्त करू -- कोनो वाक्य बीच मे नहि छोड़ू।\n\n"
        "उत्तर ठीक एहि प्रारूप मे दिअ:\n"
        "शीर्षक: <एतय शीर्षक>\n"
        "सारांश: <एतय सारांश>"
    ),
    "text_image": (
        "नीचाँ एकटा मैथिली समाचार लेखक पाठ आ ओकर तस्वीर अछि। दुनू केर उपयोग कऽ:\n"
        "1) एकटा छोट, तथ्यात्मक शीर्षक लिखू\n"
        "2) 2-4 पूर्ण वाक्यक सारांश लिखू\n\n"
        "सख्त नियम:\n"
        "- केवल शुद्ध मैथिली मे लिखू। हिंदीक कोनो शब्द भा व्याकरण प्रयोग नहि करू।\n"
        "- हर वाक्य पूर्ण रूपेँ समाप्त करू -- कोनो वाक्य बीच मे नहि छोड़ू।\n"
        "- लेख मे नहि लिखल अछि एहन कोनो नाम, संख्या, तिथि, स्थान, भा घटना नहि जोड़ू।\n\n"
        "उत्तर ठीक एहि प्रारूप मे दिअ:\n"
        "शीर्षक: <एतय शीर्षक>\n"
        "सारांश: <एतय सारांश>\n\n"
        "लेख:\n{article_text}"
    ),
}

# Flip to True ONLY after a native Maithili speaker has reviewed and
# corrected _PROMPTS_MAITHILI_DRAFT above. While False, get_prompt() raises
# for any Maithili request instead of silently running -- this is a blocking
# prerequisite from the frozen spec, not a bug. (Mirrors the generation
# pipeline's prompts.py MAITHILI_PROMPT_REVIEWED gate exactly, on purpose --
# same review event, same discipline, kept as an independent flag per file.)
MAITHILI_PROMPT_REVIEWED = True


class MaithiliPromptNotReviewedError(RuntimeError):
    """Raised when Maithili inference is attempted before native-speaker
    review of _PROMPTS_MAITHILI_DRAFT. See module docstring."""


def get_prompt(language: str, mode: str, article_text: str = "") -> str:
    lang = language.strip().lower()

    if lang == "bhojpuri":
        template = PROMPTS_BHOJPURI.get(mode)
    elif lang == "maithili":
        if not MAITHILI_PROMPT_REVIEWED:
            raise MaithiliPromptNotReviewedError(
                "The Maithili inference prompt is still an unreviewed DRAFT "
                "(see benchmark_config.py _PROMPTS_MAITHILI_DRAFT). A native "
                "Maithili speaker must review and correct it, then set "
                "MAITHILI_PROMPT_REVIEWED = True before any Maithili row can "
                "be run. This is a blocking prerequisite, not a bug."
            )
        template = _PROMPTS_MAITHILI_DRAFT.get(mode)
    else:
        raise ValueError(f"Unsupported language for prompt lookup: {language!r}")

    if template is None:
        raise ValueError(f"No frozen prompt for language={language!r} mode={mode!r}")
    if mode == "image_only":
        return template  # no {article_text} placeholder in this template
    return template.format(article_text=article_text[:6000])
# ============================================================================
# ENGLISH-INSTRUCTION FALLBACK PROMPT (new, minimal addition)
# ----------------------------------------------------------------------------
# Some models (observed: LLaVA-NeXT / Mistral-7B base on Maithili text_only)
# cannot follow instructions WRITTEN IN the target Devanagari language --
# they echo the instruction template back instead of generating. The same
# models CAN follow English instructions and still produce correct target-
# language (Devanagari) output for the actual headline/summary. This is a
# fallback ONLY: it is tried after the primary (native-language) prompt has
# already been sent and its output failed to parse. It never replaces the
# primary prompt as the first attempt, and it changes nothing about
# GENERATION_CONFIG, the output schema, or which models/modes run.
# ============================================================================

_LANGUAGE_NATIVE_NAME = {
    "bhojpuri": "Bhojpuri (भोजपुरी)",
    "maithili": "Maithili (मैथिली)",
}

_ENGLISH_FALLBACK_TEXT_TEMPLATE = (
    "Below is a {language_name} news article. Read it carefully and, based only on "
    "the facts stated in this article:\n"
    "1) Write a short, factual headline (one line)\n"
    "2) Write a 2-4 sentence summary\n\n"
    "Strict rules:\n"
    "- Write ONLY in pure {language_name} script (Devanagari). Do not use Hindi words or grammar.\n"
    "- Finish every sentence completely -- never cut off mid-sentence.\n"
    "- Do not add any names, numbers, dates, places, or events not in the article.\n\n"
    "Answer in exactly this format, nothing else:\n"
    "शीर्षक: <headline here, in {language_name}>\n"
    "सारांश: <summary here, in {language_name}>\n\n"
    "Article:\n{article_text}"
)

_ENGLISH_FALLBACK_IMAGE_ONLY_TEMPLATE = (
    "Below is an image from a {language_name} news story (no article text is given). "
    "Looking at the image:\n"
    "1) Write a plausible short headline (one line)\n"
    "2) Write a plausible 2-4 sentence summary\n\n"
    "Strict rules:\n"
    "- Write ONLY in pure {language_name} script (Devanagari). Do not use Hindi words or grammar.\n"
    "- Finish every sentence completely -- never cut off mid-sentence.\n\n"
    "Answer in exactly this format, nothing else:\n"
    "शीर्षक: <headline here, in {language_name}>\n"
    "सारांश: <summary here, in {language_name}>"
)


def get_fallback_prompt_english(language: str, mode: str, article_text: str = "") -> str:
    """English-instruction version of get_prompt(), same output-label format
    (शीर्षक:/सारांश:) so parse_model_output() needs no changes. Used ONLY as a
    retry after the primary native-language prompt's output failed to parse.
    Still subject to the Maithili gate: raises the same
    MaithiliPromptNotReviewedError if that flag is False."""
    lang = language.strip().lower()
    if lang == "maithili" and not MAITHILI_PROMPT_REVIEWED:
        raise MaithiliPromptNotReviewedError(
            "The Maithili inference prompt (including the English-instruction "
            "fallback) is gated until native-speaker review. See "
            "MAITHILI_PROMPT_REVIEWED in benchmark_config.py."
        )
    language_name = _LANGUAGE_NATIVE_NAME.get(lang, language)

    if mode == "image_only":
        return _ENGLISH_FALLBACK_IMAGE_ONLY_TEMPLATE.format(language_name=language_name)
    return _ENGLISH_FALLBACK_TEXT_TEMPLATE.format(
        language_name=language_name, article_text=article_text[:6000]
    )
    


# ============================================================================
# OUTPUT CSV SCHEMA (Freeze, append-only -- never rename/repurpose a column)
# ============================================================================
OUTPUT_COLUMNS = [
    "article_id",
    "article_language",
    "mode",              # requested modality: text_only / image_only / text_image
    "modality_used",     # actual modality sent to the model (accounts for image fallback)
    "prompt_variant_used",
    "model_id",
    "model_family",
    "prompt_version",
    "gold_headline",
    "generated_headline",
    "gold_summary",
    "generated_summary",
    "image_path",
    "image_status",      # n/a | used | absent | unreadable
    "parse_status",       # ok | parse_failed | skipped | blocked_pending_review | not_applicable | exception
    "language_flag",     # script-level: OK / EMPTY_OUTPUT / NO_SCRIPT_DETECTED / ENGLISH_LEAKAGE / NON_DEVANAGARI_OUTPUT
    "drift_flag",         # marker-based: OK / DRIFT
    "truncation_flag",   # yes / no
    "repetition_flag",   # yes / no
    "hindi_markers",
    "maithili_markers",
    "bhojpuri_markers",
    "nepali_marker_count",
    "n_new_tokens",
    "error",
    "raw_output",
    "article_text",
    "generated_at",
]