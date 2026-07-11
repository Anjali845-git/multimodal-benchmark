

## 2026-06-29

### Storage Investigation

Observed:

- /mnt/Data reached 100% utilization.
- pip installation failed with "No space left on device".

Performed:

- Investigated Hugging Face cache.
- Obtained supervisor approval.
- Removed unused cached models:
  - Qwen2.5-14B-Instruct
  - Qwen2.5-7B-Instruct
  - DeepSeek-R1-Distill-Qwen-7B
  - Gemma-2-9B
  - OpenHathi
  - Airavata

Purpose:
Free storage for multimodal VLM experiments.



## 2026-07-01

### Environment Stabilization

Verified final common environment.

Confirmed

- Python 3.9.13
- Torch 2.6.0
- Transformers 4.53.3
- Accelerate 1.10.1
- Torchvision installed successfully

Qwen2.5-VL processor now loads successfully.

Qwen2.5-VL model loads successfully.

Verified

device_map="auto"

Verified GPU allocation.

No environment changes required.

---

### Project Organization

Created model-specific directories.

Qwen2.5-VL

- generated/
    - text_only/
    - image_only/
    - text_image/
    - metrics/

- logs/

Project structure frozen.

---

### Inference Pipeline

Designed reusable inference pipeline.

Separate notebooks planned for

11_qwen_text_only_inference.ipynb

12_qwen_image_only_inference.ipynb

13_qwen_text_image_inference.ipynb

14_qwen_metrics.ipynb

Pipeline intended to be reused across all VLMs.

---

### Prompt Engineering

Started prompt validation.

Created multiple prompt variants.

Compared outputs on representative articles.

Manual evaluation initiated.

Native language validation pending.

Prompt not yet frozen.











Current project status

This is honestly where I think you stand.

Environment                ██████████ 100%

Storage                    ██████████ 100%

Project Structure          ██████████ 100%

Documentation              █████████░ 90%

Qwen Loading               ██████████ 100%

Inference Pipeline         █████████░ 90%

Prompt Engineering         ████████░░ 80%

Language Validation        ███░░░░░░░ 30%

Manual Evaluation          ██░░░░░░░░ 20%

Metrics                    ░░░░░░░░░░ 0%

LLaVA                      ░░░░░░░░░░ 0%

IDEFICS2                   ░░░░░░░░░░ 0%

InstructBLIP               ░░░░░░░░░░ 0%

MiniCPM                    ░░░░░░░░░░ 0%

InternVL                   ░░░░░░░░░░ 0%


















---

## 01 July 2026

### Model Loading Progress

Successfully standardized a single frozen environment for all VLM experiments.

Validated successful loading of

- Qwen2.5-VL-3B-Instruct
- LLaVA-NeXT
- IDEFICS2-8B
- InstructBLIP-Flan-T5-XL

Common loading configuration

- torch_dtype=torch.float16
- device_map="auto"

No BitsAndBytes.

Verified that all four models load successfully across dual RTX3090 GPUs.

Created independent loading notebooks for each model.

GPU memory is released after validation by shutting down kernels while retaining downloaded checkpoints in the HuggingFace cache.

Current HuggingFace cache includes all verified models.

Remaining loading tasks

- InternVL2.5-4B
- MiniCPM-V-2.6

After completion of loading validation, work will continue on prompt engineering and model-specific inference notebooks.




## 2026-07-01 — Vision-Language Model Environment Validation

Completed environment validation for the planned VLM benchmark.

Successfully verified model loading, processor/tokenizer initialization, GPU placement using `device_map="auto"`, and evaluation mode for:

- Qwen2.5-VL-3B-Instruct
- LLaVA-NeXT (v1.6 Mistral 7B)
- IDEFICS2-8B
- InstructBLIP (Flan-T5 XL)
- InternVL2.5-4B

MiniCPM-V-2.6 loading required Hugging Face gated repository access. Browser access was granted, and the shared server authentication was updated to use an authorized Hugging Face account before continuing model validation.

All loading notebooks follow a unified structure to simplify downstream benchmarking and inference development.





# Session Log — Multimodal Benchmark Pipeline Audit & Multi-Model Notebook Prep

**Date:** 2026-07-07
**Scope:** `benchmark_config.py`, `common_utils.py`, Qwen2.5-VL inference notebooks (11/12/13),
and preparatory (not-yet-integrated) inference notebooks for LLaVA-NeXT, IDEFICS2, InstructBLIP.
**Project:** Maithili/Bhojpuri multimodal news headline + summary generation benchmark
(text_only / image_only / text_image, across multiple VLMs).

---

## 1. Why this session happened

Prompt engineering for the pilot-20 benchmark needed fixing: summaries were truncating
mid-sentence, and a 3-variant prompt A/B/C comparison hadn't produced a clear winner.
Over the course of the session this expanded into a full pipeline audit after real
model runs surfaced additional problems (parse failures, language drift, decoding
loops) — some of which were genuine bugs, and one fix I introduced made things
**worse**, which is recorded honestly below (Section 5).

---

## 2. Confirmed root causes / findings (verified, not guessed)

These are facts established by direct evidence during this session — safe to treat
as settled unless new evidence appears:

- **Original `max_new_tokens=192` was too low.** Devanagari tokenizes to far more
  tokens per word than Latin script, so headline+summary regularly overran the
  budget and cut off mid-sentence. Raised to `512`.

- **The A/B/C prompt-variant comparison was genuinely inconclusive**, not a triage
  failure. All 3 variants scored `parse_status=ok` and `language_flag=OK` on every
  row; Hindi-marker counts were only elevated on the one article explicitly labeled
  "Maithili-Hindi Mixed." No variant was statistically distinguishable from the
  others. A fresh prompt (v2) was written instead of picking a winner, incorporating
  native-script language naming (मैथिली / भोजपुरी) and an explicit
  "finish every sentence" instruction.

- **`get_done_ids()` had a real resume/retry bug.** It treated *any* row already
  present in the output CSV as "done," including `exception` and `skipped` rows.
  After `qwen_vl_utils` was installed (fixing an earlier `ModuleNotFoundError`),
  `image_only` inference still produced zero real output — because the resume
  logic saw the old broken rows in the CSV and skipped regenerating them entirely.
  **Fixed:** `get_done_ids()` now only treats `ok` / `parse_failed` as complete;
  `exception` / `skipped` rows are always retried. `run_inference()` also now
  purges stale rows for anything being retried, to avoid duplicate CSV lines.

- **`qwen-vl-utils` install failure was a system-level issue, not a code bug.**
  `pip install qwen-vl-utils` tried to build the `av` dependency from source and
  failed on missing system FFmpeg libraries (`libavformat`, `libavcodec`, etc.).
  Fixed with `pip install --only-binary :all: qwen-vl-utils` (uses a pre-built wheel).

- **The "other AI" diagnosis that `build_inputs()` was broken for Qwen2.5-VL was
  independently verified FALSE.** The claim was that
  `processor.apply_chat_template(messages, tokenize=False)` silently drops image
  content before the processor ever sees it. This is incorrect specifically for
  Qwen2-VL/2.5-VL: their chat template is written to emit literal vision
  placeholder tokens (`<|vision_start|><|image_pad|><|vision_end|>`) into the
  rendered string whenever a message contains an image content block — this is
  the exact, official pattern from Qwen's own model card and the `qwen_vl_utils`
  README. Corroborating evidence: Qwen2-VL raises a hard error on a
  placeholder-token/image-embedding count mismatch; the actual pipeline runs
  completed 20/20 with zero `exception` rows (only `skipped` for genuinely
  missing image files) — which would not be possible if the image were truly
  absent from the model input. **No change was made to `build_inputs()`.**
  A `debug_inspect_inputs()` helper was added so this can be independently
  re-verified on any single example (prints `pixel_values` shape and counts
  image placeholder tokens inside `input_ids`).

- **Two specific images (`MT0002.jpg`, `MT0006.jpg`) cause decoding collapse
  in BOTH `image_only` and `text_image` modes** — output degenerates into
  ~280 repeated `!` characters. Same two articles fail in both modes; `text_only`
  never fails on them. This points to something about those specific images
  (not yet root-caused — corrupted file, unusual resolution/aspect ratio, or a
  genuine model uncertainty trigger are all still open possibilities). Not
  resolved this session; flagged for direct image inspection.

- **`text_image` mode showed additional decoding-loop repetition** on other rows
  (e.g. MT0004, MT0007) — the identical sentence repeated 2–3 times verbatim.
  This directly explains part of why `text_image` metrics were worse than
  `text_only`: duplicated sentences dilute ROUGE/BERTScore even when the
  underlying content was otherwise fine.

- **Genuine Nepali-language drift was found and was going undetected.**
  `MT0003`, `MT0004`, `MT0009` (and others) drifted into Nepali grammar
  (`भएको छ`, `छन्`, `थियो`, `गरेको`) in `image_only` / `text_image` outputs.
  The existing `language_flag` is script-based (Devanagari vs. Latin) and
  cannot catch this, since Nepali is also pure Devanagari.

- **`image_only` mode scoring far below `text_only` is expected model behavior,
  not a bug.** By design, `image_only` gives the model no article text
  (`NO_TEXT_PLACEHOLDER` only) — so a 3B-parameter VLM producing generic,
  ungrounded captions about a photo (e.g. "a man used his phone" instead of the
  actual news event) is a real, reportable finding about model capability, not
  something the pipeline should paper over.

---

## 3. Fixes actually applied and validated

All of the below were tested (unit-tested against real observed data from the
pilot run, or verified via reasoning against Qwen's documented behavior) before
being handed over:

| Fix | File | Status |
|---|---|---|
| `max_new_tokens` 192 → 512 | `benchmark_config.py` | ✅ Applied, working |
| Prompt v1 → v2 (native-script language naming, finish-every-sentence rule) | `benchmark_config.py` | ✅ Applied, working |
| `get_done_ids()` resume-bug fix (exception/skipped rows now retried) | `common_utils.py` | ✅ Applied, working |
| Stale-row purge in `run_inference()` (prevents duplicate CSV rows on retry) | `common_utils.py` | ✅ Applied, working |
| Markdown-bold stripping in `parse_model_output()` (`**Headline:**` etc.) | `common_utils.py` | ✅ Applied, working |
| `nepali_markers` heuristic column | `common_utils.py` / `benchmark_config.py` | ✅ Tested against real drift rows, works — **kept, non-destructive** |
| `repetition_flag` decoding-loop detector | `common_utils.py` / `benchmark_config.py` | ✅ Tested against real `!!!!` and duplicate-sentence rows, works — **kept, non-destructive** |
| `debug_inspect_inputs()` diagnostic helper | `common_utils.py` | ✅ Added, standalone, opt-in only |

---

## 4. ⚠️ Regression introduced and reverted — read this before touching `GENERATION_CONFIG` again

In the same pass as the fixes above, `repetition_penalty=1.3` and
`no_repeat_ngram_size=3` were added to `GENERATION_CONFIG`, intended to stop the
decoding-collapse rows described in Section 2. **This made output quality and
metrics measurably WORSE across the board** — the penalty over-suppressed
normal word repetition (which is common and legitimate in natural Devanagari
prose), producing shorter, choppier, less informative summaries even on
previously-healthy rows.

**Decision:** these two generation-config parameters should be **removed**,
reverting `GENERATION_CONFIG` to plain greedy decoding
(`do_sample=False, num_beams=1, max_new_tokens=512`, no repetition penalty).
The `repetition_flag` diagnostic column (Section 3) stays — it's a passive
detector, not a generation-time intervention, and correctly identifies the
~4 problem rows without touching the other 16.

**Status at end of session:** the user is restoring their own last-known-good
`benchmark_config.py` / `common_utils.py` (from before this regression) rather
than having it patched further this session. **Do not re-add
`repetition_penalty` / `no_repeat_ngram_size` without re-testing on the full
pilot-20 set first**, and compare metrics before/after directly rather than
assuming it helps.

---

## 5. Current pipeline status by model

| Model | text_only | image_only | text_image | Notes |
|---|---|---|---|---|
| **Qwen2.5-VL-3B** | ✅ Working, good metrics | ⚠️ Working, but 2 rows (MT0002/MT0006) decoding-collapse; Nepali drift on some rows | ⚠️ Working, but same 2 rows + sentence-repetition on others | Core pipeline; needs `GENERATION_CONFIG` reverted per Section 4 before re-running |
| **LLaVA-NeXT** | 🟡 Notebook ready, not integrated | 🟡 Notebook ready, not integrated | 🟡 Notebook ready, not integrated | Needs `build_inputs()` branch + `MODELS` entry pasted in; `text_only` needs a live check (may not be supported cleanly on all transformers versions) |
| **IDEFICS2** | 🟡 Notebook ready, not integrated | 🟡 Notebook ready, not integrated | 🟡 Notebook ready, not integrated | Needs `build_inputs()` branch + `MODELS` entry; `do_image_splitting` setting and `images=` list-nesting need a one-time live check |
| **InstructBLIP** | ❌ Not applicable (architectural — see Section 6) | 🟡 Notebook ready, not integrated | 🟡 Notebook ready, not integrated | Q-Former architecture, no chat template; generate() output-trimming logic assumes a decoder-only checkpoint (Vicuna) — will silently misbehave if switched to an encoder-decoder checkpoint (Flan-T5) |
| **InternVL** | — | — | — | Not started |
| **MiniCPM** | — | — | — | Not started |

🟢 = done and verified · 🟡 = code delivered, integration + live verification pending · ❌ = not applicable

---

## 6. Why InstructBLIP has no `text_only` mode

Qwen2.5-VL / LLaVA-NeXT / IDEFICS2 are all **token-interleaved**: the image
becomes placeholder tokens living inside the same text sequence via a chat
template, so removing the image and keeping pure text is a well-defined,
supported ablation for all three.

InstructBLIP is **Q-Former based**: a frozen Q-Former compresses the image into
a fixed set of query embeddings concatenated with the text embeddings *before*
the language model runs. There is no supported HuggingFace path for "run this
with the image absent." Bypassing the Q-Former to feed the underlying frozen
LLM pure text would be benchmarking a different model, not a no-image ablation
of InstructBLIP. **Decision: skip `text_only` for this model and report it as
an architectural limitation in the writeup**, not a missing/failed run.

---

## 7. Deliverables from this session (file manifest)

All delivered to `/mnt/user-data/outputs/` during the session:

**Core pipeline (Qwen) — ⚠️ superseded by the Section 4 regression, needs reverting:**
- `benchmark_config.py`
- `common_utils.py`
- `11_qwen_text_only_inference.py`
- `12_qwen_image_only_inference_FINAL.py`
- `13_qwen_text_image_inference_FINAL.py`
- `updated_triage_cell.py` (small snippet to paste into 11/12/13's last cell)

**LLaVA-NeXT — standalone, not yet integrated:**
- `PASTE_LATER_llava_build_inputs_snippet.py`
- `21_llava_text_only_inference.py`
- `22_llava_image_only_inference.py`
- `23_llava_text_image_inference.py`

**IDEFICS2 — standalone, not yet integrated:**
- `PASTE_LATER_idefics2_build_inputs_snippet.py`
- `31_idefics2_text_only_inference.py`
- `32_idefics2_image_only_inference.py`
- `33_idefics2_text_image_inference.py`

**InstructBLIP — standalone, not yet integrated:**
- `PASTE_LATER_instructblip_build_inputs_snippet.py`
- `41_instructblip_text_only_SKIPPED_explanation.py` (explanatory stub, not runnable code)
- `42_instructblip_image_only_inference.py`
- `43_instructblip_text_image_inference.py`

Every notebook above (LLaVA/IDEFICS2/InstructBLIP) includes a **one-row manual
verification cell** immediately before the full 20-row batch call — prints
`inputs.keys()`, `pixel_values.shape`, and a sample raw generation, so a bad
integration is caught on row 1, not after processing all 20.

---

## 8. Action items — in order

1. **Restore your last-known-good `benchmark_config.py` / `common_utils.py`**
   (pre-`repetition_penalty` regression). Re-run Qwen text_only/image_only/
   text_image and confirm metrics return to the earlier good baseline.
2. **Optionally re-add just the `nepali_markers` and `repetition_flag` diagnostic
   columns** (Section 3) on top of the restored files — these were validated as
   useful and did not cause the regression. Do **not** re-add the
   `GENERATION_CONFIG` changes without re-testing.
3. **Investigate `MT0002.jpg` / `MT0006.jpg` directly** (dimensions, file
   integrity, aspect ratio) to root-cause the decoding collapse — a
   `inspect_image_file()` helper was added to `common_utils.py` for this if
   still present after your restore; otherwise it's a simple `PIL.Image.open()`
   + `.size` check.
4. **Once the core pipeline is confirmed stable**, paste in the LLaVA-NeXT
   `build_inputs()` branch + `MODELS` entry, run the one-row manual test in
   notebook 21, and only then run the full batch. Repeat for IDEFICS2 (32) and
   InstructBLIP (42).
5. **Do not tune `GENERATION_CONFIG` per model** (e.g. don't give InstructBLIP
   the beam-search settings from HuggingFace's own demo) — the whole point of
   a frozen, identical generation config across models is a fair comparison.
   If a model's quality looks poor under greedy decoding, that's a valid,
   reportable finding, not something to individually tune away.
6. **InternVL and MiniCPM notebooks**: not yet created. Same 3-notebook pattern
   (text_only / image_only / text_image) plus a `build_inputs()` branch will be
   produced the same way when requested.

---

## 9. Key things to remember going forward

- The **prompt wording is identical across every model** — only each model's
  `build_inputs()` branch changes how that same prompt gets tokenized/formatted
  for its specific processor API. If quality differs across models, that's a
  fair model-capability comparison, not a prompt inconsistency.
- **Resume logic is now correct**: only `ok`/`parse_failed` rows are treated as
  "done." Deleting the output CSV is no longer strictly necessary to force a
  clean retry after a code fix — but doing so is still the simplest way to
  guarantee a fully fresh run when generation parameters change.
- **`image_only` mode is supposed to hallucinate away from the gold text** in
  cases where the photo is generic/decorative — this is a real ablation result,
  not something to "fix" via prompting.
- **Any future "AI-suggested" diagnosis of `build_inputs()` being broken for
  Qwen should be treated with the same skepticism applied in Section 2** —
  verify against Qwen's actual documented chat-template behavior and the
  absence/presence of hard errors before accepting it.