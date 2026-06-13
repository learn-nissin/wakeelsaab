import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import logging

import os

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    def __init__(self, model_name: str = None, use_mock_fallback: bool = True):
        default_local = r"C:\Users\learn\AI\Models\InLegal-Sbert"
        if os.path.exists(default_local) and (not model_name or model_name == "bhavyagiri/InLegal-Sbert"):
            self.model_name = default_local
        else:
            self.model_name = model_name or os.environ.get("EMBEDDING_MODEL_PATH") or os.environ.get("EMBEDDING_MODEL_NAME") or "bhavyagiri/InLegal-Sbert"
        self.use_mock_fallback = use_mock_fallback
        self.tokenizer = None
        self.model = None
        self._initialized = False

    def _initialize(self):
        if self._initialized:
            return
        try:
            logger.info(f"Loading local embedding model: {self.model_name}...")
            # Set local_files_only=False to allow downloading on first run
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=False)
            self.model = AutoModel.from_pretrained(self.model_name, local_files_only=False)
            self._initialized = True
            logger.info("Local embedding model loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load local embedding model {self.model_name}: {e}")
            if self.use_mock_fallback:
                logger.warning("Falling back to deterministic mock embedding generator (768-dimensional vectors).")
                self._initialized = True
            else:
                raise e

    def get_embedding(self, text: str) -> list[float]:
        return self.get_embeddings([text])[0]

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        self._initialize()
        
        # If model is loaded successfully
        if self.model and self.tokenizer:
            try:
                encoded_input = self.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )
                with torch.no_grad():
                    model_output = self.model(**encoded_input)
                
                # Perform mean pooling
                token_embeddings = model_output[0]
                attention_mask = encoded_input['attention_mask']
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                pooled = sum_embeddings / sum_mask
                return pooled.cpu().numpy().tolist()
            except Exception as e:
                logger.error(f"Error computing embeddings with model: {e}")
                if self.use_mock_fallback:
                    return [self._generate_mock_vector(t) for t in texts]
                raise e
        else:
            # Mock fallback
            return [self._generate_mock_vector(t) for t in texts]

    def _generate_mock_vector(self, text: str) -> list[float]:
        import hashlib
        import re
        # Tokenize and generate deterministic word-level embeddings
        all_words = [w.strip().lower() for w in re.findall(r'\w+', text)]
        
        # Filter out common stop words to prevent high-frequency noise from masking content overlap
        stop_words = {
            "what", "is", "the", "of", "and", "a", "to", "in", "that", "it", "on", 
            "for", "with", "as", "was", "at", "by", "an", "be", "this", "are", 
            "which", "or", "how", "why", "where", "who", "whom", "does", "do", "did"
        }
        words = [w for w in all_words if w not in stop_words]
        
        if not words:
            words = all_words if all_words else [text.strip().lower()]
        
        vector = np.zeros(768, dtype=np.float32)
        for word in words:
            # MD5 hash of the word is deterministic across python processes
            h = hashlib.md5(word.encode('utf-8')).digest()
            seed = int.from_bytes(h[:4], byteorder='big')
            state = np.random.RandomState(seed)
            word_vector = state.randn(768).astype(np.float32)
            vector += word_vector
            
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()
