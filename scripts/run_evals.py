import os
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from indexing.pipeline import VectorIndex
from embeddings.pipeline import EmbeddingGenerator
from retrieval.pipeline import HybridRetriever
from reranking.pipeline import CrossEncoderReranker
from generation.pipeline import GroundedGenerator
from evaluation.pipeline import RAGEvaluator

def main():
    db_path = "data/indexes/wakeelsaab.db"
    # Target path for evaluation artifact report
    artifact_report_path = r"C:\Users\learn\.gemini\antigravity-ide\brain\0c8b6a3c-32c7-45aa-82a5-4b5587858101\evaluation_report.md"
    
    if not os.path.exists(db_path):
        print(f"Error: SQLite index database not found at {db_path}.")
        sys.exit(1)
        
    print("Initializing evaluation suite...")
    index = VectorIndex(db_path=db_path)
    embedding_gen = EmbeddingGenerator(use_mock_fallback=True)
    retriever = HybridRetriever(index=index, embedding_generator=embedding_gen)
    reranker = CrossEncoderReranker(use_mock_fallback=True)
    generator = GroundedGenerator(use_mock_fallback=True)
    
    evaluator = RAGEvaluator(index, retriever, reranker, generator)
    
    print("Running retrieval evaluation...")
    retrieval_results = evaluator.evaluate_retrieval()
    
    print("Running generation evaluation...")
    generation_results = evaluator.evaluate_generation()
    
    # Format the markdown report
    report = []
    report.append("# WakeelSaab RAG Pipeline Evaluation Report\n")
    report.append("This document summarizes the offline evaluation benchmark results for the WakeelSaab RAG pipeline on the Constitution of India.\n")
    
    report.append("## Summary Metrics\n")
    metrics = retrieval_results["metrics"]
    report.append("| Metric | Value | Description |")
    report.append("| :--- | :--- | :--- |")
    report.append(f"| **Hit Rate @ 1** | {metrics['hit_rate_at_1']:.2%} | Probability that the exact relevant article is ranked 1st |")
    report.append(f"| **Hit Rate @ 3** | {metrics['hit_rate_at_3']:.2%} | Probability that the exact relevant article is in the top 3 |")
    report.append(f"| **Hit Rate @ 5** | {metrics['hit_rate_at_5']:.2%} | Probability that the exact relevant article is in the top 5 |")
    report.append(f"| **MRR (Mean Reciprocal Rank)** | {metrics['mrr']:.4f} | Reciprocal rank average of correct answers (higher is better) |")
    report.append(f"| **Citation Accuracy** | {generation_results['citation_accuracy']:.2%} | % of answers that cited the expected article correctly |")
    report.append("\n")
    
    report.append("## Retrieval Detailed Performance\n")
    report.append("| Query | Expected Section | Found Rank | Status |")
    report.append("| :--- | :--- | :---: | :---: |")
    for r in retrieval_results["results"]:
        rank = r["found_rank"]
        status = "✅ PASS" if rank is not None and rank <= 3 else "⚠️ MISSED TOP 3"
        rank_str = str(rank) if rank is not None else "Not Found"
        report.append(f"| {r['query']} | `{r['expected']}` | {rank_str} | {status} |")
    report.append("\n")
    
    report.append("## Grounded Generation Detailed Performance\n")
    report.append("| Query | Expected Section | Cited Sections | Citation Correct? |")
    report.append("| :--- | :--- | :--- | :---: |")
    for g in generation_results["results"]:
        cited_str = ", ".join([f"`{c}`" for c in g["cited"]]) if g["cited"] else "None"
        status = "✅ YES" if g["has_expected_citation"] else "❌ NO"
        report.append(f"| {g['query']} | `{g['expected']}` | {cited_str} | {status} |")
    report.append("\n")
    
    report_text = "\n".join(report)
    
    # Save the report
    try:
        report_dir = Path(artifact_report_path).parent
        report_dir.mkdir(parents=True, exist_ok=True)
        with open(artifact_report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"Evaluation report generated successfully: {artifact_report_path}")
    except Exception as e:
        print(f"Error saving evaluation report: {e}")
        
    index.close()

if __name__ == "__main__":
    main()
