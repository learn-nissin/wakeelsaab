import os
import sys
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from indexing.pipeline import VectorIndex
from embeddings.pipeline import EmbeddingGenerator
from retrieval.pipeline import HybridRetriever
from reranking.pipeline import CrossEncoderReranker
from generation.pipeline import GroundedGenerator
from observability.pipeline import QueryTrace

# Set up logging level (set to WARNING to keep CLI clean, or INFO for observability logs)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

def print_banner():
    print("=" * 60)
    print("                 WAKEEL SAAB - LEGAL AI RAG                    ")
    print("       Offline-capable RAG for the Constitution of India       ")
    print("=" * 60)
    print("Type your questions below. Enter 'exit' or 'quit' to close.")
    print("-" * 60)

def main():
    db_path = "data/indexes/wakeelsaab.db"
    if not os.path.exists(db_path):
        print(f"Error: Vector index database not found at {db_path}.")
        print("Please run 'python scripts/index_documents.py' first.")
        sys.exit(1)
        
    print("Initializing RAG Pipeline Components (please wait)...")
    
    # 1. Initialize components
    index = VectorIndex(db_path=db_path)
    embedding_gen = EmbeddingGenerator(use_mock_fallback=True)
    retriever = HybridRetriever(index=index, embedding_generator=embedding_gen)
    reranker = CrossEncoderReranker(use_mock_fallback=True)
    generator = GroundedGenerator(use_mock_fallback=True)
    
    print_banner()
    
    try:
        while True:
            try:
                query = input("\nWakeelSaab > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break
                
            if not query:
                continue
                
            if query.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
                
            print("\n[Thinking...]")
            
            # Start trace
            trace = QueryTrace(query=query)
            
            # Perform query reformulation if conversational (more than 3 words)
            mode = os.environ.get("WAKEELSAAB_MODE", "offline")
            search_query = query
            if len(query.split()) > 3:
                from ui.server import reformulate_query_online, reformulate_query_offline
                if mode == "online":
                    search_query = reformulate_query_online(query)
                else:
                    search_query = reformulate_query_offline(query)
                print(f"[Search Query: {search_query}]")

            # 1. Retrieve
            t0 = time.time()
            # Retrieve 15 candidates for fusion/reranking using reformulated search query
            retrieved_docs = retriever.retrieve(search_query, limit=15)
            trace.log_retrieval(count=len(retrieved_docs), elapsed=time.time() - t0)
            
            # 2. Rerank
            t1 = time.time()
            reranked_docs = reranker.rerank(query, retrieved_docs)
            # Take top 3 for final generation context
            generation_context = reranked_docs[:3]
            trace.log_reranking(count=len(generation_context), elapsed=time.time() - t1)
            
            # 3. Generate
            t2 = time.time()
            result = generator.generate(query, generation_context)
            trace.log_generation(
                model=result.get("model", "unknown"),
                citations_count=len(result.get("citations", [])),
                elapsed=time.time() - t2
            )
            
            # Finalize trace
            trace_data = trace.finalize()
            
            # Print Output
            print("\n" + "=" * 50)
            print("ANSWER:")
            print("=" * 50)
            print(result["answer"])
            
            print("\n" + "=" * 50)
            print("CITATIONS:")
            print("=" * 50)
            if result["citations"]:
                for cit in result["citations"]:
                    print(f"{cit['citation_key']} - {cit['heading']} (ID: {cit['chunk_id']})")
            else:
                print("No citations found.")
                
            print("\n" + "=" * 50)
            print("PERFORMANCE TRACE:")
            print("=" * 50)
            print(f"Trace ID: {trace_data['trace_id']}")
            print(f"Retrieval latency: {trace_data['timings']['retrieval_seconds']:.3f}s")
            print(f"Reranking latency: {trace_data['timings']['reranking_seconds']:.3f}s")
            print(f"Generation latency: {trace_data['timings']['generation_seconds']:.3f}s")
            print(f"Total turnaround  : {trace_data['timings']['total_seconds']:.3f}s")
            print("=" * 50)
            
    finally:
        index.close()

if __name__ == "__main__":
    main()
