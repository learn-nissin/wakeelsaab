from evaluation.pipeline import RAGEvaluator

class MockRetriever:
    def retrieve(self, query, limit=15):
        # Check query and return a simulated chunk mapping to expected section
        if "equality" in query.lower() or "14" in query.lower():
            section_id = "art_14"
        elif "19" in query.lower():
            section_id = "art_19"
        elif "untouchability" in query.lower() or "17" in query.lower():
            section_id = "art_17"
        elif "personal liberty" in query.lower() or "21" in query.lower():
            section_id = "art_21"
        elif "uniform civil" in query.lower() or "44" in query.lower():
            section_id = "art_44"
        elif "president" in query.lower() or "54" in query.lower():
            section_id = "art_54"
        elif "education" in query.lower() or "21a" in query.lower():
            section_id = "art_21a"
        elif "amend" in query.lower() or "368" in query.lower():
            section_id = "art_368"
        elif "preamble" in query.lower():
            section_id = "preamble"
        elif "remedies" in query.lower() or "32" in query.lower():
            section_id = "art_32"
        else:
            section_id = "unknown"
            
        return [
            {
                "chunk_id": f"{section_id}_chunk_1",
                "corpus": "CONSTITUTION",
                "section_type": "ARTICLE",
                "section_id": section_id,
                "heading": f"Heading of {section_id}",
                "text": f"Simulated text for {section_id}"
            }
        ]

class MockReranker:
    def rerank(self, query, documents):
        # Simply return documents as ranked
        return documents

class MockGenerator:
    def generate(self, query, context):
        if not context:
            return {"answer": "I cannot answer", "citations": [], "model": "mock"}
            
        first = context[0]
        sec_id = first["section_id"]
        return {
            "answer": f"Simulated answer referencing [1]",
            "citations": [
                {
                    "citation_key": "[1]",
                    "chunk_id": f"{sec_id}_chunk_1",
                    "heading": f"Heading of {sec_id}"
                }
            ],
            "model": "mock_llm"
        }

def test_evaluator_metrics():
    # Instantiate evaluator with mock objects
    evaluator = RAGEvaluator(
        index=None,
        retriever=MockRetriever(),
        reranker=MockReranker(),
        generator=MockGenerator()
    )
    
    # Evaluate retrieval
    ret_res = evaluator.evaluate_retrieval(k_list=[1, 3])
    metrics = ret_res["metrics"]
    
    # Since our mock retriever is programmed to return the correct expected section at rank 1 for all queries:
    assert metrics["hit_rate_at_1"] == 1.0
    assert metrics["hit_rate_at_3"] == 1.0
    assert metrics["mrr"] == 1.0
    assert len(ret_res["results"]) == 10
    
    # Evaluate generation
    gen_res = evaluator.evaluate_generation()
    assert gen_res["citation_accuracy"] == 1.0
    assert len(gen_res["results"]) == 10
    assert gen_res["results"][0]["has_expected_citation"] is True
