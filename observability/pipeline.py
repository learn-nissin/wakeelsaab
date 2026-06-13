import time
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class QueryTrace:
    def __init__(self, query: str, log_dir: str = "data/logs"):
        import uuid
        self.trace_id = str(uuid.uuid4())[:8]  # Short unique ID for cleaner logs
        self.query = query
        self.start_time = time.time()
        
        self.retrieval_time = 0.0
        self.reranking_time = 0.0
        self.generation_time = 0.0
        self.total_time = 0.0
        
        self.retrieved_count = 0
        self.reranked_count = 0
        self.citations_count = 0
        self.model = "unknown"
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log_retrieval(self, count: int, elapsed: float):
        self.retrieved_count = count
        self.retrieval_time = elapsed

    def log_reranking(self, count: int, elapsed: float):
        self.reranked_count = count
        self.reranking_time = elapsed

    def log_generation(self, model: str, citations_count: int, elapsed: float):
        self.model = model
        self.citations_count = citations_count
        self.generation_time = elapsed

    def finalize(self):
        self.total_time = time.time() - self.start_time
        
        trace_data = {
            "trace_id": self.trace_id,
            "query": self.query,
            "timings": {
                "retrieval_seconds": round(self.retrieval_time, 4),
                "reranking_seconds": round(self.reranking_time, 4),
                "generation_seconds": round(self.generation_time, 4),
                "total_seconds": round(self.total_time, 4)
            },
            "counts": {
                "retrieved": self.retrieved_count,
                "reranked": self.reranked_count,
                "citations": self.citations_count
            },
            "model": self.model
        }
        
        logger.info(
            f"QueryTrace [{self.trace_id}] - Query: '{self.query}' | "
            f"Retrieve: {self.retrieved_count} docs in {self.retrieval_time:.3f}s | "
            f"Rerank: {self.reranked_count} docs in {self.reranking_time:.3f}s | "
            f"Generate: {self.model} in {self.generation_time:.3f}s | "
            f"Total: {self.total_time:.3f}s"
        )
        
        trace_file = self.log_dir / f"trace_{self.trace_id}.json"
        try:
            with open(trace_file, "w") as f:
                json.dump(trace_data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save QueryTrace log to {trace_file}: {e}")
            
        return trace_data
