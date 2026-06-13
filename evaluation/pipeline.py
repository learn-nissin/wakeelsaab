import time
import logging
from indexing.pipeline import VectorIndex
from retrieval.pipeline import HybridRetriever
from reranking.pipeline import CrossEncoderReranker
from generation.pipeline import GroundedGenerator

logger = logging.getLogger(__name__)

# A baseline golden dataset for the Constitution of India RAG
GOLDEN_DATASET = [
    {
        "query": "Which article guarantees equality before law?",
        "expected_section_id": "art_14"
    },
    {
        "query": "What does Article 19 guarantee to citizens?",
        "expected_section_id": "art_19"
    },
    {
        "query": "Which article deals with the abolition of untouchability?",
        "expected_section_id": "art_17"
    },
    {
        "query": "What is the protection of life and personal liberty?",
        "expected_section_id": "art_21"
    },
    {
        "query": "Which article provides for a Uniform Civil Code?",
        "expected_section_id": "art_44"
    },
    {
        "query": "Which article outlines the election of the President?",
        "expected_section_id": "art_54"
    },
    {
        "query": "Which article specifies the right to education for children?",
        "expected_section_id": "art_21a"
    },
    {
        "query": "Which article deals with the power of Parliament to amend the Constitution?",
        "expected_section_id": "art_368"
    },
    {
        "query": "What is the Preamble of the Constitution?",
        "expected_section_id": "preamble"
    },
    {
        "query": "What does Article 32 say about Constitutional Remedies?",
        "expected_section_id": "art_32"
    }
]

class RAGEvaluator:
    def __init__(self, index: VectorIndex, retriever: HybridRetriever, reranker: CrossEncoderReranker, generator: GroundedGenerator):
        self.index = index
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator

    def evaluate_retrieval(self, k_list=[1, 3, 5]) -> dict:
        """
        Evaluate retrieval and reranking using Hit Rate @ K and MRR @ K
        """
        results = []
        
        for item in GOLDEN_DATASET:
            query = item["query"]
            expected = item["expected_section_id"]
            
            # 1. Retrieve candidates
            retrieved = self.retriever.retrieve(query, limit=15)
            
            # 2. Rerank
            ranked = self.reranker.rerank(query, retrieved)
            
            # Track ranks of expected_section_id
            found_rank = None
            for idx, doc in enumerate(ranked, start=1):
                if doc["section_id"].lower() == expected.lower():
                    found_rank = idx
                    break
            
            results.append({
                "query": query,
                "expected": expected,
                "found_rank": found_rank
            })
            
        # Compute metrics
        metrics = {}
        total = len(GOLDEN_DATASET)
        
        for k in k_list:
            hits = sum(1 for r in results if r["found_rank"] is not None and r["found_rank"] <= k)
            metrics[f"hit_rate_at_{k}"] = round(hits / total, 4)
            
        # Compute Mean Reciprocal Rank (MRR)
        mrr = 0.0
        for r in results:
            if r["found_rank"] is not None:
                mrr += 1.0 / r["found_rank"]
        metrics["mrr"] = round(mrr / total, 4)
        
        return {
            "metrics": metrics,
            "results": results
        }

    def evaluate_generation(self) -> dict:
        """
        Evaluate Grounded Generation citation accuracy and faithfulness
        """
        generation_results = []
        correct_citations = 0
        total = len(GOLDEN_DATASET)
        
        for item in GOLDEN_DATASET:
            query = item["query"]
            expected = item["expected_section_id"]
            
            # 1. Search top 3 documents
            retrieved = self.retriever.retrieve(query, limit=15)
            ranked = self.reranker.rerank(query, retrieved)
            top_contexts = ranked[:3]
            
            # 2. Generate grounded answer
            response = self.generator.generate(query, top_contexts)
            
            # Evaluate: Did the response correctly cite the expected section?
            citations = response.get("citations", [])
            cited_section_ids = [c["chunk_id"].split("_chunk_")[0].lower() for c in citations if c.get("chunk_id")]
            
            has_expected_citation = expected.lower() in cited_section_ids
            if has_expected_citation:
                correct_citations += 1
                
            generation_results.append({
                "query": query,
                "expected": expected,
                "cited": cited_section_ids,
                "has_expected_citation": has_expected_citation,
                "answer": response["answer"]
            })
            
        return {
            "citation_accuracy": round(correct_citations / total, 4),
            "results": generation_results
        }
