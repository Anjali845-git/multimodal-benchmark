# VLM Benchmark — Run Health Check & Review Findings

**Setup:** 6 VLMs × 3 modalities (text_only, image_only, text_image) × 10k rows (5k Maithili + 5k Bhojpuri) ≈ 180k generation calls, via `common_utils.py` + `benchmark_config.py`. Runs on the remote GPU server (not the Claude cloud session).

---

## A. Watch these every time you check the run

For each model, read the `[done] mode=... | ok=N parse_failed=N skipped=N error=N` line and check the predictions CSV.

1. **error=N nonzero → a model is silently failing.** The per-row `try/except` swallows adapter crashes. If a model shows `error` ≈ total rows, its predictions file is empty/garbage. (Previously the most likely cause was an InstructBLIP-family model hitting the unimplemented `instructblip_style` adapter — this is now fixed, see section D.)
2. **parse_failed rate.** High `parse_failed` means the model isn't producing the `शीर्षक:` / `सारांश:` labeled format → the shared `_chat_template_adapter` may be wrong for that model (only Qwen2.5-VL is confirmed).
3. **truncation_flag rate.** If high, `max_new_tokens=220` is too tight for Devanagari — outputs are getting cut off and will score artificially low across ALL models.
4. **Empty / tiny predictions.csv** for any (model, mode) = wasted hours. Catch early.
5. **image_only rows with image_status=absent** are running blind (no image, no text) and producing hallucinated output.

## B. Fixes from the code review (do before trusting numbers)

1. **[HIGH] Maithili prompt leak** — remove the literal `[अनुवाद-मातृभाषी समीक्षा लंबित ...]` bracket text from all 3 Maithili templates in `benchmark_config.py`. It's sent to the model on every Maithili row.
2. **[HIGH] Raise `max_new_tokens`** ~220 → ~400–512; re-check truncation rate on a pilot.
3. **[HIGH] `instructblip_style` adapter — DONE.** Was a placeholder raising `NotImplementedError` on every row. Implemented (see section D for the fix and the model-limitation finding it surfaced).
4. **[HIGH] Smoke-test each model** on ~20 rows per mode BEFORE the full run. Qwen2.5-VL's and InstructBLIP's (flan-t5-xl) adapters are now confirmed; other chat_template models (LLaVA-NeXT, IDEFICS2, etc.) still need per-model verification.
5. **[MED] Rename `gold_summary` → `reference_summary`** in the output schema — the summary is silver, not gold (spec F3/D1).
6. **[MED] Skip `image_only` rows with no usable image** instead of running them blind.

## C. Minor

`RANDOM_SEED` is logged but never applied (harmless under greedy). Foreign-marker trailing spaces diverge from the generation-side lists. Maithili target-marker list is still the un-reviewed draft — use as a signal only.

## D. Confirmed model-architecture limitations (not code bugs — do not keep re-patching these)

These are cases where the adapter code is verified correct but the underlying model cannot do what the benchmark asks of it. Report them as findings about the model, not as open bugs.

1. **LLaVA-NeXT (llava-v1.6-mistral-7b-hf), image_only mode, Maithili/Bhojpuri** — the model sometimes cannot follow native-script (Devanagari) instructions and falls back to generating Hindi instead of Maithili, or echoes the prompt template back. Root-caused by testing: with the native Devanagari prompt it fails/echoes; with the same request phrased as **English instructions** (asking for Devanagari *output*) it correctly generates real Maithili/Bhojpuri text. Fix applied: an English-instruction fallback that retries once, only on parse failure, using the same output labels and same generation config — does not change methodology otherwise. Tracked via the `prompt_variant_used` column (`native` vs `english_fallback`).

2. **InstructBLIP (Salesforce/instructblip-flan-t5-xl), image_only mode, Maithili/Bhojpuri — model cannot produce Devanagari output at all.**
   - *Original bug (fixed):* `_instructblip_style_adapter` was a placeholder raising `NotImplementedError` on every row (100% `error` status).
   - *Second bug found and fixed:* after implementing the adapter, all rows still returned empty output (`EMPTY_OUTPUT`, `raw_output` = NaN). Root cause: flan-t5 is an **encoder-decoder** model, unlike the decoder-only backbones (Mistral, etc.) used by the other adapters. `model.generate()` on encoder-decoder models returns *only* the newly generated tokens — the input is consumed by the encoder and never appears in the output sequence. The adapter had copied the decoder-only slicing pattern (`output_ids[:, input_len:]`), which chopped off real generated content, sometimes all of it. Fix: removed the slicing entirely for this adapter; decode `output_ids` directly.
   - *Remaining finding, confirmed as a model limitation, not a bug:* with the slicing bug fixed, InstructBLIP now generates real text, but only **plain English image captions** (e.g. "a comic with a tiger and a lion", "two indian and pakistani players walk across the field") — it does not attempt the शीर्षक:/सारांश: labeled format and does not produce Devanagari script at all, regardless of prompt language or phrasing (unlike LLaVA-NeXT, where an English-instruction fallback successfully produced native-script output). A subset of rows still generate empty output (immediate EOS), consistent with the model operating far outside its training distribution for this task. flan-t5-xl's language backbone was trained almost entirely on English tasks and has no real capacity for Devanagari generation — this is not fixable via prompt engineering.
   - *Recommendation:* keep the fixed adapter (it's correct), but mark InstructBLIP's Maithili/Bhojpuri image_only results as a reportable model limitation (English-only captioning ceiling) rather than continuing to chase a "fix." Decide whether to keep it in the benchmark as a documented negative result or exclude it from non-English scoring.




# VLM Benchmark — Run Health Check & Review Findings

**Setup:** 6 VLMs × 3 modalities (text_only, image_only, text_image) × 10k rows (5k Maithili + 5k Bhojpuri) ≈ 180k generation calls, via `common_utils.py` + `benchmark_config.py`. Runs on the remote GPU server (not the Claude cloud session).

---

## A. Watch these every time you check the run

For each model, read the `[done] mode=... | ok=N parse_failed=N skipped=N error=N` line and check the predictions CSV.

1. **error=N nonzero → a model is silently failing.** The per-row `try/except` swallows adapter crashes. If a model shows `error` ≈ total rows, its predictions file is empty/garbage. (Previously the most likely cause was an InstructBLIP-family model hitting the unimplemented `instructblip_style` adapter — this is now fixed, see section D.)
2. **parse_failed rate.** High `parse_failed` means the model isn't producing the `शीर्षक:` / `सारांश:` labeled format → the shared `_chat_template_adapter` may be wrong for that model (only Qwen2.5-VL is confirmed).
3. **truncation_flag rate.** If high, `max_new_tokens=220` is too tight for Devanagari — outputs are getting cut off and will score artificially low across ALL models. Separately, for InstructBLIP specifically, watch for *input* truncation too (see section D.2) — the article text gets cut at 512 tokens before it ever reaches the model, which is a different thing from the output-side `truncation_flag` column.
4. **Empty / tiny predictions.csv** for any (model, mode) = wasted hours. Catch early.
5. **image_only rows with image_status=absent** are running blind (no image, no text) and producing hallucinated output.

## B. Fixes from the code review (do before trusting numbers)

1. **[HIGH] Maithili prompt leak** — remove the literal `[अनुवाद-मातृभाषी समीक्षा लंबित ...]` bracket text from all 3 Maithili templates in `benchmark_config.py`. It's sent to the model on every Maithili row.
2. **[HIGH] Raise `max_new_tokens`** ~220 → ~400–512; re-check truncation rate on a pilot.
3. **[HIGH] `instructblip_style` adapter — DONE.** Was a placeholder raising `NotImplementedError` on every row. Implemented and fixed for both `image_only` and `text_image` (see section D for the fixes and the model-limitation findings they surfaced). `text_only` is correctly N/A for this model — see D.2.
4. **[HIGH] Smoke-test each model** on ~20 rows per mode BEFORE the full run. Qwen2.5-VL's and InstructBLIP's (flan-t5-xl) adapters are now confirmed across all their supported modes; other chat_template models (LLaVA-NeXT, IDEFICS2, etc.) still need per-model verification.
5. **[MED] Rename `gold_summary` → `reference_summary`** in the output schema — the summary is silver, not gold (spec F3/D1).
6. **[MED] Skip `image_only` rows with no usable image** instead of running them blind.

## C. Minor

`RANDOM_SEED` is logged but never applied (harmless under greedy). Foreign-marker trailing spaces diverge from the generation-side lists. Maithili target-marker list is still the un-reviewed draft — use as a signal only.

## D. Confirmed model-architecture limitations (not code bugs — do not keep re-patching these)

These are cases where the adapter code is verified correct but the underlying model cannot do what the benchmark asks of it. Report them as findings about the model, not as open bugs.

1. **LLaVA-NeXT (llava-v1.6-mistral-7b-hf), image_only mode, Maithili/Bhojpuri** — the model sometimes cannot follow native-script (Devanagari) instructions and falls back to generating Hindi instead of Maithili, or echoes the prompt template back. Root-caused by testing: with the native Devanagari prompt it fails/echoes; with the same request phrased as **English instructions** (asking for Devanagari *output*) it correctly generates real Maithili/Bhojpuri text. Fix applied: an English-instruction fallback that retries once, only on parse failure, using the same output labels and same generation config — does not change methodology otherwise. Tracked via the `prompt_variant_used` column (`native` vs `english_fallback`).

2. **InstructBLIP (Salesforce/instructblip-flan-t5-xl) — full status across all 3 modes.**

   - **text_only: genuinely N/A, not a bug, not fixable.** InstructBLIP is Q-Former based — a frozen Q-Former compresses the image into a fixed set of query embeddings that get concatenated with the text embeddings *before* the language model runs at all. There is no supported HuggingFace path for running with the image absent (unlike LLaVA/Qwen/IDEFICS2, which are token-interleaved via a chat template and can validly run text-only). Do not hand-roll a workaround that bypasses the Q-Former to feed the frozen LLM pure text directly — that would benchmark a different model (the base LLM alone), not InstructBLIP. Mark this row N/A in results tables; note it as an architectural limitation in the writeup.

   - **image_only and text_image: both now run correctly after two code bugs were found and fixed.**
     - *Bug 1 (fixed):* `_instructblip_style_adapter` was a placeholder raising `NotImplementedError` on every row (100% `error` status).
     - *Bug 2 (fixed):* after implementing the adapter, all rows returned empty output (`EMPTY_OUTPUT`, `raw_output` = NaN). Root cause: flan-t5 is **encoder-decoder**, unlike the decoder-only backbones (Mistral, etc.) the other adapters use. `model.generate()` on encoder-decoder models returns *only* the newly generated tokens — the input is consumed by the encoder and never appears in the output sequence. The adapter had copied the decoder-only slicing pattern (`output_ids[:, input_len:]`), which chopped off real generated content, sometimes all of it. Fix: removed the slicing; decode `output_ids` directly.
     - *Bug 3 (fixed, text_image only):* article text can run 1900–3000+ tokens, but flan-t5's position embeddings cap at 512, causing a hard crash (`RuntimeError: tensor size mismatch`) inside `generate()`. Fix: added `truncation=True, max_length=512` to the processor call. Only affects `text_image` in practice — `image_only` prompts were already well under 512 tokens. Side effect worth flagging in the writeup: article text beyond ~512 tokens is silently cut before the model ever sees it, separate from the output-side `truncation_flag` column.
     - *Remaining finding, confirmed as a model limitation, not a bug, in BOTH image_only and text_image:* with all three bugs fixed, InstructBLIP generates real text, but only **plain English image captions** (e.g. "a comic with a tiger and a lion", "two indian and pakistani players walk across the field", "a man in a white shirt is posing with a phone", "two men walk across a field") — it never attempts the शीर्षक:/सारांश: labeled format and never produces Devanagari script, regardless of prompt language/phrasing or whether article text is included alongside the image (unlike LLaVA-NeXT, where an English-instruction fallback successfully produced native-script output). Giving it article text in `text_image` mode did not visibly change its behavior — it still just captions the image in English, ignoring the text. A subset of rows in both modes still generate empty output (immediate EOS), consistent with the model operating far outside its training distribution for this task. flan-t5-xl's language backbone was trained almost entirely on English tasks and has no real capacity for Devanagari generation — not fixable via prompt engineering.
     - *Recommendation:* keep the fixed adapter (it's correct and confirmed working for both modes). Mark InstructBLIP's Maithili/Bhojpuri `image_only` and `text_image` results as a reportable model limitation (English-only captioning ceiling, text input has no visible effect) rather than continuing to chase a "fix." Decide whether to keep it in the benchmark as a documented negative result or exclude it from non-English scoring.