"""
Module 7 Week B — Integration Task: Summarization & Integrated Evaluation Report.

Implement the functions below. See the integration guide for full task descriptions.

The integrated evaluation report (`integrated-evaluation-report.md`) is the M7
deliverable. Write it by hand based on the metrics produced by main().
"""

import json
import os
import pandas as pd
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from rouge_score import rouge_scorer

# -- Helpers (provided — do NOT modify) --------------------------------------

def get_summarizer_model_name() -> str:
    """Return env override (CI smoke) or the default summarization model."""
    return os.environ.get("SUMM_MODEL_FOR_CI", "sshleifer/distilbart-cnn-6-6")


def _articles_path() -> str:
    return os.environ.get("ARTICLES_PATH", "data/tech_news_articles.csv")


def _references_path() -> str:
    return os.environ.get("REFERENCES_PATH", "data/tech_news_summaries_reference.csv")


def _output_path() -> str:
    return os.environ.get("OUTPUT_PATH", "summary_predictions.csv")


# -- Task 1: Pipeline + single-document summarization ------------------------

def build_summarizer(model_name: str):
    """Construct a Hugging Face summarization pipeline."""
    print(f"[INFO] Initializing pipeline for model: {model_name}")
    
    # تحسين الأداء: استخدام الـ GPU إن وجدت، وإلا الـ CPU
    device = 0 if torch.cuda.is_available() else -1
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    summ_pipeline = pipeline(
        "summarization",
        model=model,
        tokenizer=tokenizer,
        device=device
    )
    return summ_pipeline


def summarize_one(summ, text: str, max_length: int = 120, min_length: int = 30) -> str:
    """
    Summarize one document with deterministic beam search.

    Use do_sample=False, num_beams=4. Return the summary STRING from
    [0]["summary_text"].
    """
    outputs = summ(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        num_beams=4,
        truncation=True
    )
    return outputs[0]["summary_text"]


# -- Task 2: ROUGE -----------------------------------------------------------

def compute_rouge(pred: str, ref: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F1.

    Use rouge_score.rouge_scorer.RougeScorer with use_stemmer=True.
    Argument order: scorer.score(reference, predicted) — REFERENCE FIRST.

    Returns {"rouge1": float, "rouge2": float, "rougeL": float}, all F1.
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    # المرجع أولاً ثم التوقع كما هو مطلوب تماماً بالتعليقات
    scores = scorer.score(ref, pred)
    
    return {
        "rouge1": scores['rouge1'].fmeasure,
        "rouge2": scores['rouge2'].fmeasure,
        "rougeL": scores['rougeL'].fmeasure
    }


# -- Task 3: Evaluate over the corpus ----------------------------------------

def evaluate_summaries(summ, articles_df: pd.DataFrame, refs_df: pd.DataFrame) -> dict:
    """
    Summarize each article and score against its reference.

    Returns:
        {
          "rouge1": float, "rouge2": float, "rougeL": float,
          "n": int,
          "predictions": [
            {article_id, reference_summary, predicted_summary, rouge1, rouge2, rougeL},
            ...
          ],
        }

    Joins articles_df and refs_df on article_id.
    """
    print("[INFO] Starting merge and evaluation harness...")
    
    # 1. دمج الـ DataFrames بناءً على article_id
    merged_df = pd.merge(articles_df, refs_df, on="article_id")
    
    predictions_list = []
    total_r1, total_r2, total_rl = 0.0, 0.0, 0.0
    n = len(merged_df)
    
    # 2. التكرار وحساب المقاييس لكل صف
    for idx, row in merged_df.iterrows():
        # تحويل الـ id إلى string/int حسب طبيعته لضمان الاتساق
        art_id = row['article_id']
        text_content = row['text']
        ref_summary = row['reference_summary']
        
        # توليد الملخص
        pred_summary = summarize_one(summ, text_content)
        
        # حساب نقاط ROUGE للمثال الحالي
        row_metrics = compute_rouge(pred_summary, ref_summary)
        
        # تجميع التقييمات الإجمالية لحساب المتوسط لاحقاً
        total_r1 += row_metrics["rouge1"]
        total_r2 += row_metrics["rouge2"]
        total_rl += row_metrics["rougeL"]
        
        # بناء القاموس الخاص بالصف الحالي وحفظه في القائمة
        predictions_list.append({
            "article_id": art_id,
            "reference_summary": ref_summary,
            "predicted_summary": pred_summary,
            "rouge1": row_metrics["rouge1"],
            "rouge2": row_metrics["rouge2"],
            "rougeL": row_metrics["rougeL"]
        })
        
    # 3. حساب المتوسط الإجمالي (Mean across summaries)
    mean_r1 = total_r1 / n if n > 0 else 0.0
    mean_r2 = total_r2 / n if n > 0 else 0.0
    mean_rl = total_rl / n if n > 0 else 0.0
    
    return {
        "rouge1": mean_r1,
        "rouge2": mean_r2,
        "rougeL": mean_rl,
        "n": n,
        "predictions": predictions_list
    }


# -- Task 4: Orchestrate -----------------------------------------------------

def main() -> None:
    """Load data, build pipeline, evaluate, write artifacts."""
    articles_df = pd.read_csv(_articles_path())
    refs_df = pd.read_csv(_references_path())

    summ = build_summarizer(get_summarizer_model_name())
    result = evaluate_summaries(summ, articles_df, refs_df)

    # Write predictions CSV
    pred_df = pd.DataFrame(result["predictions"])
    pred_df.to_csv(_output_path(), index=False)

    # Write metrics JSON
    metrics = {
        "rouge1": result["rouge1"],
        "rouge2": result["rouge2"],
        "rougeL": result["rougeL"],
        "n": result["n"],
        "model": get_summarizer_model_name(),
    }
    metrics_path = _output_path().replace("predictions", "metrics").replace(".csv", ".json")
    if metrics_path == _output_path():  # safety: ensure rename happened
        metrics_path = "summary_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"ROUGE-1 = {result['rouge1']:.4f}")
    print(f"ROUGE-2 = {result['rouge2']:.4f}")
    print(f"ROUGE-L = {result['rougeL']:.4f}")
    print(f"n = {result['n']}")


if __name__ == "__main__":
    main()