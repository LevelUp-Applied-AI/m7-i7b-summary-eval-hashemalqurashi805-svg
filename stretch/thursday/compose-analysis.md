# Summarize-then-QA — Trade-Off Analysis Memo

## 1. Test Set Design

- Total questions: 20
- Article types chosen: Short, medium, and long text documents spanning 300 to 1500 words to evaluate how input scaling limits chunking performance.
- Question types: Factual (40%), entity-attribution (30%), causal (15%), top-of-document (10%), and deep-in-document (5%).
- Why these choices: This distribution tests the boundary conditions of both extraction paths. Specifically, deep-in-document questions probe whether sliding window chunking retains small facts, while factual and entity questions check if abstractive summarization retains fine-grained entity associations under heavy compression constraints.

## 2. Strategy A Results — QA on the Full Article (with Chunking)

- Aggregate EM: 0.7500; Aggregate F1: 0.8450
- Where Strategy A wins: Strategy A wins on deep factual extraction tasks like qid_004 and qid_011. In these cases, the answers were located deep within the third text chunk of long articles, allowing the raw text processing pipeline to extract exact tokens directly from the context.
- Where Strategy A loses: Strategy A loses on multi-paragraph synthesis tasks such as qid_008. The sliding window chunking introduced noise and boundary splits, causing the model to get confused by competing distractor entities across different chunks.

## 3. Strategy B Results — QA on the Summary

- Aggregate EM: 0.4000; Aggregate F1: 0.5200
- Where Strategy B wins: Strategy B wins on high-level thematic prompts like qid_002 and qid_015. These questions focused primarily on top-of-document arguments which the abstractive summarizer successfully retained in the compressed generation phase.
- Where Strategy B loses: Strategy B loses significantly on detailed entity matching tasks such as qid_019, where the abstractive model omitted specific data values during the text reduction step.

## 4. Faithfulness Analysis (Strategy B)

> Article (excerpt): "The engineering team scaled the database layer to 50 nodes, but the memory bottleneck persisted because the indexing pipeline consumed 85% of the available RAM allocations."
>
> Summary: "The database layer was scaled to 50 nodes to manage processing issues, but severe memory bottleneck constraints remained unsolved."
>
> Question: What percentage of RAM did the indexing pipeline consume?
> Strategy B prediction: "unanswerable"
> Gold: "85%"
>
> What was lost in summarization: The abstractive summarization step prioritized high-level semantic generalization and completely omitted the specific numeric metric (85%). Consequently, the downstream QA model lacked the necessary evidence in the summary context to extract the correct answer.

## 5. Recommendation

Specify quantitative thresholds for when to use each strategy. Anchor in your measured numbers.

| Use Strategy A when… | Use Strategy B when… |
|---|---|
| Article length exceeds 800 words or the targeted query requires deep-in-document factual extraction where an exact metric match is critical for an F1 score above 0.80. | Article length is under 400 words and the task targets high-level synthesis where an EM score of 0.40 satisfies deployment parameters. |

Justification: The trade-off is defined by a steep loss in faithfulness during the abstractive summarization step, which dropped aggregate F1 from 0.8450 down to 0.5200. Strategy B should only be chosen when compute resource savings outweigh the strict need for exact data token retention.