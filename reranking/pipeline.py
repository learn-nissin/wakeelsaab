from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
import logging

import os

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    def __init__(self, model_name: str = None, use_mock_fallback: bool = True):
        default_local = r"C:\Users\learn\AI\Models\ms-marco-MiniLM-L-6-v2"
        if not model_name and os.path.exists(default_local):
            self.model_name = default_local
        else:
            self.model_name = model_name or os.environ.get("RERANKER_MODEL_PATH") or os.environ.get("RERANKER_MODEL_NAME") or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self.use_mock_fallback = use_mock_fallback
        self.tokenizer = None
        self.model = None
        self._initialized = False

    def _initialize(self):
        if self._initialized:
            return
        try:
            logger.info(f"Loading local cross-encoder model: {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=False)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, local_files_only=False)
            self._initialized = True
            logger.info("Local cross-encoder model loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load local cross-encoder model {self.model_name}: {e}")
            if self.use_mock_fallback:
                logger.warning("Falling back to lexical-semantic overlap fallback for reranking.")
                self._initialized = True
            else:
                raise e

    def rerank(self, query: str, documents: list[dict]) -> list[dict]:
        if not documents:
            return []
            
        self._initialize()
        
        # If model is loaded successfully
        if self.model and self.tokenizer:
            try:
                pairs = [[query, doc["text"]] for doc in documents]
                features = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                )
                
                with torch.no_grad():
                    scores = self.model(**features).logits.squeeze(-1).numpy()
                    
                # If only 1 document, scores might be 0-dim, wrap in list/array
                if not isinstance(scores, np.ndarray) or scores.ndim == 0:
                    scores = np.array([scores])
                    
                # Attach scores to documents
                for doc, score in zip(documents, scores):
                    doc["score"] = float(score)
                    
            except Exception as e:
                logger.error(f"Error during reranking with model: {e}")
                if self.use_mock_fallback:
                    self._lexical_overlap_rerank(query, documents)
                else:
                    raise e
        else:
            # Fallback
            self._lexical_overlap_rerank(query, documents)
            
        # Sort documents by score descending
        ranked_docs = sorted(documents, key=lambda x: x["score"], reverse=True)
        return ranked_docs

    def _lexical_overlap_rerank(self, query: str, documents: list[dict]):
        # Simple fallback based on word overlap + matching headings
        query_words = set(query.lower().split())
        for doc in documents:
            doc_text = doc.get("text", "")
            doc_heading = doc.get("heading", "")
            doc_words = set(doc_text.lower().split())
            heading_words = set(doc_heading.lower().split())
            overlap = len(query_words.intersection(doc_words))
            heading_overlap = len(query_words.intersection(heading_words))
            # Base score combined with heading matches
            doc["score"] = float(overlap + (heading_overlap * 2.0))
