# RAGAS evaluation set

Create a UTF-8 JSONL file with one object per line and these fields:

```json
{"question":"What does the source say about the topic?","reference":"A short answer supported by the indexed source."}
```

Use questions and references grounded in the documents indexed in `data/sample`.
Do not score placeholder or synthetic references as evidence of production
quality. The evaluator runs each question through dense-only and hybrid
retrieval, generates an answer, then reports RAGAS faithfulness, context recall,
and factual correctness for each strategy.
