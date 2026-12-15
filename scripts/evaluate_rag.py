"""Compare dense-only and hybrid RAG retrieval with RAGAS.

The input JSONL contains one object per line with `question` and `reference`.
The indexed corpus and LLM credentials are configured the same way as the app.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path


def _load_questions(path: Path) -> list[dict[str, str]]:
    questions = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, raw in enumerate(source, 1):
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            question = str(item.get("question", "")).strip()
            reference = str(item.get("reference", "")).strip()
            if not question or not reference:
                raise ValueError(f"Line {line_number} needs non-empty question and reference fields")
            questions.append({"question": question, "reference": reference})
    if not questions:
        raise ValueError("Evaluation dataset is empty")
    return questions


async def _collect_samples(questions: list[dict[str, str]], strategy: str,
                           top_k: int, tenant_id: str) -> list[dict]:
    from src.generation.generator import generate_response
    from src.ingestion.vector_store import get_store, search as vector_search
    from src.search.search import search_passages

    samples = []
    for item in questions:
        question = item["question"]
        if strategy == "hybrid":
            passages, sources, _, tie_subjects = await search_passages(question, tenant_id=tenant_id)
            passages, sources = passages[:top_k], sources[:top_k]
        else:
            docs = vector_search(get_store(), question, k=top_k, tenant_id=tenant_id)
            passages = [doc.metadata.get("original_text", doc.page_content) for doc in docs]
            sources = [doc.metadata.get("filename") or doc.metadata.get("fichier", "unknown") for doc in docs]
            tie_subjects = set()

        response = await generate_response(
            question, passages, sources, history=[], tie_subjects=tie_subjects,
        )
        samples.append({
            "user_input": question,
            "retrieved_contexts": passages,
            "response": response,
            "reference": item["reference"],
        })
    return samples


async def _evaluate_strategy(questions: list[dict[str, str]], strategy: str,
                             top_k: int, tenant_id: str):
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics.collections import Faithfulness, FactualCorrectness, LLMContextRecall
    from src.generation.generator import _llm

    if _llm is None:
        raise RuntimeError("Configure LLM_API_KEY (and optional LLM_BASE_URL) before evaluation")
    samples = await _collect_samples(questions, strategy, top_k, tenant_id)
    dataset = EvaluationDataset.from_list(samples)
    judge = LangchainLLMWrapper(_llm)
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(llm=judge),
            LLMContextRecall(llm=judge),
            FactualCorrectness(llm=judge),
        ],
        llm=judge,
        show_progress=True,
    )
    return result.to_pandas()


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(override=False)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSONL file with question and reference fields")
    parser.add_argument("--top-k", type=int, default=4, help="Retrieved passages per question (default: 4)")
    parser.add_argument("--tenant-id", default=os.getenv("RAG_EVAL_TENANT_ID", ""))
    parser.add_argument("--output-dir", type=Path, default=Path("data/eval/results"))
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    questions = _load_questions(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for strategy in ("dense", "hybrid"):
        scores = asyncio.run(_evaluate_strategy(questions, strategy, args.top_k, args.tenant_id))
        output = args.output_dir / f"{strategy}.csv"
        scores.to_csv(output, index=False)
        summaries[strategy] = scores.mean(numeric_only=True).to_dict()
        print(f"\n{strategy} retrieval scores ({len(scores)} questions):")
        print(json.dumps(summaries[strategy], indent=2))
        print(f"Per-question scores: {output}")

    import pandas as pd
    comparison = pd.DataFrame.from_dict(summaries, orient="index")
    comparison.to_csv(args.output_dir / "comparison.csv", index_label="strategy")
    print("\nMean metric comparison:")
    print(comparison.to_string())


if __name__ == "__main__":
    main()
