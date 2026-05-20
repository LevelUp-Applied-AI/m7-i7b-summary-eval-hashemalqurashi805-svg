import time
import json
import csv
import pandas as pd
from transformers import pipeline
from rouge_score import rouge_scorer

# النماذج الأربعة المستهدفة في التحدي الثالث
MODELS = {
    "t5-small": "t5-small",
    "distilbart-xsum-12-1": "sshleifer/distilbart-xsum-12-1",
    "distilbart-cnn-12-6": "sshleifer/distilbart-cnn-12-6",
    "distilbart-cnn-6-6": "sshleifer/distilbart-cnn-6-6"
}

def main():
    print("[INFO] Loading datasets for multi-model evaluation...")
    # استخدام أول 15 إلى 20 مقالاً لإجراء فحص مقارنة سريع وعملي للوقت
    articles_df = pd.read_csv("data/tech_news_articles.csv").head(15)
    refs_df = pd.read_csv("data/tech_news_summaries_reference.csv")
    merged = pd.merge(articles_df, refs_df, on="article_id")
    
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    results = []
    
    for name, path in MODELS.items():
        print(f"\n[INFO] Evaluating checkpoint: {name}...")
        try:
            # تهيئة الأنبوب حسب نوع البنية البرمجية للنموذج
            if "t5" in name:
                summ_pipeline = pipeline("summarization", model=path, tokenizer=path)
            else:
                summ_pipeline = pipeline("summarization", model=path)
                
            start_time = time.time()
            total_r1, total_r2, total_rl = 0, 0, 0
            
            for _, row in merged.iterrows():
                pred = summ_pipeline(
                    row["text"], 
                    max_length=120, 
                    min_length=30, 
                    do_sample=False, 
                    num_beams=4,
                    truncation=True
                )[0]["summary_text"]
                
                scores = scorer.score(row["reference_summary"], pred)
                total_r1 += scores["rouge1"].fmeasure
                total_r2 += scores["rouge2"].fmeasure
                total_rl += scores["rougeL"].fmeasure
                
            elapsed = time.time() - start_time
            mean_latency = elapsed / len(merged)
            
            results.append({
                "model": name,
                "rouge1": round(total_r1 / len(merged), 4),
                "rouge2": round(total_r2 / len(merged), 4),
                "rougeL": round(total_rl / len(merged), 4),
                "mean_latency_sec": round(mean_latency, 4)
            })
            print(f"[PROGRESS] {name} evaluated -> Mean Latency: {mean_latency:.2f}s | ROUGE-L: {total_rl / len(merged):.4f}")
        except Exception as e:
            print(f"[ERROR] Failed to process {name}: {str(e)}")

    # حفظ مخرجات المقارنة المطلوبة للقرص
    csv_file = "model_comparison.csv"
    with open(csv_file, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "rouge1", "rouge2", "rougeL", "mean_latency_sec"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[SUCCESS] Multi-model comparisons saved to: {csv_file}")

if __name__ == "__main__":
    main()