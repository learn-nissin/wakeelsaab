import os
import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from ingestion.pipeline import load_docling_json_batches_as_parsed_document
from normalization.pipeline import normalize_parsed_document
from chunking.pipeline import chunk_sections
from embeddings.pipeline import EmbeddingGenerator
from indexing.pipeline import VectorIndex

# Set up logging to stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("index_documents")

def main():
    json_dir = "data/processed"
    db_path = "data/indexes/wakeelsaab.db"
    
    logger.info("Starting indexing pipeline...")
    logger.info(f"Ingesting docling JSON batches from: {json_dir}")
    
    # 1. Ingestion
    try:
        parsed_doc = load_docling_json_batches_as_parsed_document(json_dir, "Constitution of India")
        logger.info(f"Successfully loaded document with {parsed_doc.page_count} pages.")
    except Exception as e:
        logger.error(f"Failed during ingestion phase: {e}")
        sys.exit(1)
        
    # 2. Normalization
    logger.info("Normalizing parsed document into legal sections...")
    sections = normalize_parsed_document(parsed_doc)
    logger.info(f"Extracted {len(sections)} sections (Articles, Preamble, Schedules).")
    
    # 3. Chunking
    logger.info("Chunking sections...")
    chunks = chunk_sections(sections)
    logger.info(f"Created {len(chunks)} ChunkRecords (one per section).")
    
    # 4. Initialize embedding generator
    logger.info("Initializing Embedding Generator (bhavyagiri/InLegal-Sbert)...")
    embedding_gen = EmbeddingGenerator(model_name="bhavyagiri/InLegal-Sbert", use_mock_fallback=True)
    
    # 5. Initialize vector index
    logger.info(f"Initializing SQLite vector database at {db_path}...")
    index = VectorIndex(db_path=db_path)
    logger.info("Clearing existing entries from the index...")
    index.clear()
    
    # 6. Generate embeddings in small batches to preserve memory
    batch_size = 16
    total_chunks = len(chunks)
    logger.info(f"Generating embeddings and indexing in batches of {batch_size}...")
    
    try:
        for i in range(0, total_chunks, batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_texts = [c.text for c in batch_chunks]
            
            logger.info(f"Processing batch {i // batch_size + 1}/{(total_chunks + batch_size - 1) // batch_size} (chunks {i} to {min(i + batch_size, total_chunks)})...")
            
            # Generate embeddings
            embeddings = embedding_gen.get_embeddings(batch_texts)
            
            # Index chunks
            index.add_chunks(batch_chunks, embeddings)
            
        logger.info("All chunks and embeddings successfully indexed!")
    except Exception as e:
        logger.error(f"Failed during indexing/embedding generation: {e}")
        sys.exit(1)
    finally:
        index.close()
        logger.info("Database connection closed.")

if __name__ == "__main__":
    main()
