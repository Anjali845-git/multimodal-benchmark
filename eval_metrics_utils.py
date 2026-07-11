"""
eval_metrics_utils.py
======================
Model-agnostic evaluation pipeline for the multimodal_benchmark project.

Companion to `common_utils.py` / `benchmark_config.py`. Follows the same
"Frozen Protocol" spirit: this file should not need to change when you move
from Qwen2.5-VL to LLaVA-NeXT, IDEFICS2, InstructBLIP, InternVL2.5, or
MiniCPM-V. Only the notebook that CALLS this file changes (one line: which
model's cfg you imported / which MODEL_NAME string you pass in).

WHAT IT DOES
------------
For a single predictions CSV (the kind produced by cu.run_inference — i.e.
one row per article, with gold_headline / generated_headline / gold_summary
/ generated_summary / article_language / parse_status columns), it computes,
per (language x task):
    - BLEU        (sacrebleu, corpus-level)
    - ROUGE-1 F1  (rouge_score, averaged per-example)
    - ROUGE-2 F1  (rouge_score, averaged per-example)
    - ROUGE-L F1  (rouge_score, averaged per-example)
    - BERTScore F1 (bert_score, mean per-example)

DESIGN DECISIONS (documented so you can defend them in the paper / change
them in one place if you disagree):

1. Failed generations (parse_status != "ok", or NaN generated_* text) are
   NOT silently dropped. By default they are scored as empty-string
   predictions against the gold reference (this is what most benchmark
   papers do — a model that fails to produce parseable output should be
   penalized, not excused). Their count is still reported separately
   (`n_parse_failed`) so you can also report a parse-failure rate.
   If you want "quality-only" scores over successfully-parsed rows only,
   pass `drop_failed=True` to `evaluate_csv`.

2. Language grouping normalizes casing (`Maithili` vs `bhojpuri`) per the
   Known Bugs entry in PROJECT_MASTER.md, and reports an "All" aggregate
   row per mode/task in addition to the per-language rows.

3. BLEU uses sacrebleu's default ("13a") tokenizer. Maithili/Bhojpuri are
   space-segmented Devanagari, so whitespace-aware tokenization is
   reasonable; this is flagged as a documented choice, not a silent
   default, per the Evaluation Pipeline TODO in PROJECT_MASTER.md.

4. BERTScore has no built-in language code for Maithili/Bhojpuri, so
   `model_type` must be passed explicitly. Default is
   'bert-base-multilingual-cased' (mBERT) — swap via BERTSCORE_MODEL below
   if you and your advisor prefer xlm-roberta-large.

USAGE (minimal — see 14_qwen_metrics_template.py for the full notebook)
------------------------------------------------------------------------
    import eval_metrics_utils as em

    df = em.evaluate_csv(
        csv_path="models/Qwen2.5-VL/generated/text_only/pilot_20_predictions.csv",
        model_name="Qwen2.5-VL",
        mode="text_only",
    )
    # df is a tidy long-format DataFrame — one row per (language, task)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Lazy/optional imports with friendly errors (so importing this module never
# crashes just because bert_score/torch isn't installed yet in a fresh cell).
# ---------------------------------------------------------------------------
try:
    import sacrebleu
except ImportError as e:
    sacrebleu = None
    _sacrebleu_err = e

try:
    from rouge_score import rouge_scorer
except ImportError as e:
    rouge_scorer = None
    _rouge_err = e


class _DevanagariSafeTokenizer:
    """
    rouge_score's built-in DefaultTokenizer strips every character that
    isn't `[a-z0-9]` (see rouge_score/tokenize.py) — it was written for
    English and will silently reduce every Devanagari string to an empty
    token list, making ROUGE-1/2/L come out as a fake 0.0 for every single
    row. This tokenizer just splits on whitespace instead, which is
    appropriate for Maithili/Bhojpuri since both are space-segmented
    scripts. Always pass this explicitly to RougeScorer for this project.
    """

    def tokenize(self, text: str) -> list[str]:
        return text.split()

try:
    from bert_score import score as bertscore_score
except ImportError as e:
    bertscore_score = None
    _bertscore_err = e


# Default BERTScore backbone. mBERT is the common low-resource-Indic choice
# in the literature; swap to "xlm-roberta-large" if preferred. There is no
# official baseline-rescaling for Maithili/Bhojpuri, so rescale_with_baseline
# stays False.
BERTSCORE_MODEL = "bert-base-multilingual-cased"

TASKS = {
    "headline": ("gold_headline", "generated_headline"),
    "summary": ("gold_summary", "generated_summary"),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clean(series: pd.Series) -> list[str]:
    """NaN / non-string -> '' ; everything else -> stripped str."""
    return series.apply(lambda x: "" if pd.isna(x) else str(x).strip()).tolist()


def _normalize_language(raw: str) -> str:
    """Fix the known `Maithili` vs `bhojpuri` casing bug (see Known Bugs)."""
    if not isinstance(raw, str):
        return "Unknown"
    low = raw.strip().lower()
    if low == "maithili":
        return "Maithili"
    if low == "bhojpuri":
        return "Bhojpuri"
    if "mixed" in low:
        return "Maithili-Hindi Mixed"
    return raw.strip()


# ---------------------------------------------------------------------------
# Metric primitives — each takes parallel lists of predictions/references
# ---------------------------------------------------------------------------
def compute_bleu(preds: list[str], refs: list[str]) -> float:
    if sacrebleu is None:
        raise ImportError(
            "sacrebleu not installed. Run: pip install sacrebleu --break-system-packages"
        ) from _sacrebleu_err
    if len(preds) == 0:
        return float("nan")
    bleu = sacrebleu.corpus_bleu(preds, [refs])
    return bleu.score / 100.0  # report as 0-1 to match ROUGE/BERT scale


def compute_rouge(preds: list[str], refs: list[str]) -> dict:
    if rouge_scorer is None:
        raise ImportError(
            "rouge_score not installed. Run: pip install rouge-score --break-system-packages"
        ) from _rouge_err
    if len(preds) == 0:
        return {"rouge1": float("nan"), "rouge2": float("nan"), "rougeL": float("nan")}
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=False,
        tokenizer=_DevanagariSafeTokenizer(),
    )
    r1, r2, rl = [], [], []
    for pred, ref in zip(preds, refs):
        # rouge_score requires non-empty strings to avoid a divide-by-zero
        # warning; empty predictions correctly score 0 against non-empty refs.
        scores = scorer.score(ref if ref else " ", pred if pred else " ")
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)
    return {
        "rouge1": sum(r1) / len(r1),
        "rouge2": sum(r2) / len(r2),
        "rougeL": sum(rl) / len(rl),
    }


def compute_bertscore(
    preds: list[str],
    refs: list[str],
    model_type: str = BERTSCORE_MODEL,
    batch_size: int = 32,
) -> float:
    if bertscore_score is None:
        raise ImportError(
            "bert_score not installed. Run: pip install bert-score --break-system-packages"
        ) from _bertscore_err
    if len(preds) == 0:
        return float("nan")
    # bert_score chokes on fully-empty strings for some backbones; swap
    # empties for a single space so it still returns a (low) score instead
    # of throwing, keeping the "failed generation -> penalized" policy above.
    safe_preds = [p if p.strip() else " " for p in preds]
    safe_refs = [r if r.strip() else " " for r in refs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, f1 = bertscore_score(
            safe_preds,
            safe_refs,
            model_type=model_type,
            lang=None,
            rescale_with_baseline=False,
            batch_size=batch_size,
            verbose=False,
        )
    return f1.mean().item()


def evaluate_pairs(
    preds: list[str],
    refs: list[str],
    compute_bert: bool = True,
    bert_model_type: str = BERTSCORE_MODEL,
) -> dict:
    """All 5 metrics for one parallel list of (pred, ref) strings."""
    out = {"bleu": compute_bleu(preds, refs)}
    out.update(compute_rouge(preds, refs))
    if compute_bert:
        out["bertscore"] = compute_bertscore(preds, refs, model_type=bert_model_type)
    else:
        out["bertscore"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Main entry point: one predictions CSV -> tidy long-format results DataFrame
# ---------------------------------------------------------------------------
def evaluate_csv(
    csv_path: str | Path,
    model_name: str,
    mode: str,
    drop_failed: bool = False,
    compute_bert: bool = True,
    bert_model_type: str = BERTSCORE_MODEL,
    include_overall: bool = True,
) -> pd.DataFrame:
    """
    Evaluate one mode's predictions CSV (text_only / image_only / text_image)
    for BOTH tasks (headline, summary), broken down by article_language.

    Returns a tidy long-format DataFrame with one row per
    (model, mode, language, task):
        model, mode, language, task, n_articles, n_parse_failed,
        bleu, rouge1, rouge2, rougeL, bertscore
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    if "parse_status" in df.columns:
        n_failed_total = (df["parse_status"] != "ok").sum()
    else:
        n_failed_total = 0

    if drop_failed and "parse_status" in df.columns:
        df = df[df["parse_status"] == "ok"].copy()

    df["_language_norm"] = df.get("article_language", "Unknown").apply(_normalize_language)

    rows = []
    groups = list(df.groupby("_language_norm"))
    if include_overall:
        groups.append(("All", df))

    for lang, sub in groups:
        n_articles = len(sub)
        n_failed = (
            (sub["parse_status"] != "ok").sum() if "parse_status" in sub.columns else 0
        )
        for task, (gold_col, gen_col) in TASKS.items():
            if gold_col not in sub.columns or gen_col not in sub.columns:
                continue
            refs = _clean(sub[gold_col])
            preds = _clean(sub[gen_col])
            metrics = evaluate_pairs(
                preds, refs, compute_bert=compute_bert, bert_model_type=bert_model_type
            )
            rows.append(
                {
                    "model": model_name,
                    "mode": mode,
                    "language": lang,
                    "task": task,
                    "n_articles": n_articles,
                    "n_parse_failed": int(n_failed),
                    **metrics,
                }
            )

    result = pd.DataFrame(rows)
    # nice column order
    cols = [
        "model", "mode", "language", "task", "n_articles", "n_parse_failed",
        "bleu", "rouge1", "rouge2", "rougeL", "bertscore",
    ]
    return result[cols]


def evaluate_model_all_modes(
    model_name: str,
    mode_to_csv: dict[str, str | Path],
    drop_failed: bool = False,
    compute_bert: bool = True,
    bert_model_type: str = BERTSCORE_MODEL,
) -> pd.DataFrame:
    """
    Loop `evaluate_csv` over every mode for one model and concatenate.
    `mode_to_csv` example: {"text_only": path1, "image_only": path2, "text_image": path3}
    """
    all_dfs = []
    for mode, csv_path in mode_to_csv.items():
        csv_path = Path(csv_path)
        if not csv_path.exists():
            print(f"⚠️  Skipping {mode}: file not found -> {csv_path}")
            continue
        print(f"Evaluating {model_name} / {mode} ...")
        d = evaluate_csv(
            csv_path,
            model_name=model_name,
            mode=mode,
            drop_failed=drop_failed,
            compute_bert=compute_bert,
            bert_model_type=bert_model_type,
        )
        all_dfs.append(d)
    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------
def round_metrics(df: pd.DataFrame, ndigits: int = 3) -> pd.DataFrame:
    df = df.copy()
    for c in ["bleu", "rouge1", "rouge2", "rougeL", "bertscore"]:
        if c in df.columns:
            df[c] = df[c].round(ndigits)
    return df


def pivot_wide(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reshape the tidy long-format result into a poster-style wide table:
    rows = (model, mode), columns = language x task x metric.
    Handy for eyeballing against the reference poster layout.
    """
    metrics = ["bleu", "rouge1", "rouge2", "rougeL", "bertscore"]
    wide = df.pivot_table(
        index=["model", "mode"],
        columns=["language", "task"],
        values=metrics,
    )
    wide = wide.reorder_levels([1, 2, 0], axis=1).sort_index(axis=1)
    return wide


def infer_metrics_dirs(sample_mode_csv_path: str | Path) -> tuple[Path, Path]:
    """
    Given any one mode's predictions CSV path, e.g.
        .../models/Qwen2.5-VL/generated/text_only/pilot_20_predictions.csv
    derive:
        per_model_metrics_dir -> .../models/Qwen2.5-VL/generated/metrics/
        project_metrics_dir   -> .../metrics/   (project-root level, for the
                                  cross-model comparison table)
    This mirrors the folder layout in PROJECT_MASTER.md exactly, so nothing
    needs to be hardcoded per model — pass in whatever cfg.get_output_path()
    returns for any mode and the rest resolves itself.
    """
    p = Path(sample_mode_csv_path).resolve()
    mode_dir = p.parent                 # .../generated/text_only
    generated_dir = mode_dir.parent     # .../generated
    model_dir = generated_dir.parent    # .../models/<Model>
    models_dir = model_dir.parent       # .../models
    project_root = models_dir.parent    # .../multimodal_benchmark
    per_model_metrics_dir = generated_dir / "metrics"
    project_metrics_dir = project_root / "metrics"
    return per_model_metrics_dir, project_metrics_dir


def save_results(df: pd.DataFrame, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
    return out_path


def append_to_master(df: pd.DataFrame, master_csv_path: str | Path) -> Path:
    """
    Append/update this model's rows in the project-wide comparison table
    (the top-level `metrics/` folder), keyed on (model, mode, language, task).
    Safe to re-run: re-running the same model/mode overwrites its old rows
    instead of duplicating them.
    """
    master_csv_path = Path(master_csv_path)
    key_cols = ["model", "mode", "language", "task"]
    if master_csv_path.exists():
        existing = pd.read_csv(master_csv_path)
        existing = existing[
            ~existing.set_index(key_cols).index.isin(df.set_index(key_cols).index)
        ]
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df
    return save_results(combined, master_csv_path)