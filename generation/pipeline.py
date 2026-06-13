import os
import re
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

logger = logging.getLogger(__name__)

class GroundedGenerator:
    def __init__(self, offline_model_name: str = None, use_mock_fallback: bool = True):
        self.use_mock_fallback = use_mock_fallback
        self.tokenizer = None
        self.model = None
        self.gguf_model = None
        self.use_ollama = False
        self.ollama_model = "llama3.1:latest"
        self._initialized = False

    def _initialize_local(self):
        if self._initialized:
            return
            
        mode = os.environ.get("WAKEELSAAB_MODE", "offline")
        if mode in ("online", "hybrid"):
            self.use_ollama = False
            self._initialized = True
            return
            
        # Offline mode: strictly use llama3.1 under Ollama
        self.use_ollama = True
        self.ollama_model = "llama3.1:latest"
        self._initialized = True

    def generate(self, query: str, context_chunks: list[dict], chat_history: list = None) -> dict:
        if not context_chunks:
            return {
                "answer": "I cannot answer the question because no legal sources were provided.",
                "citations": [],
                "model": "no_context"
            }
        self._initialize_local()
        
        # 1. Build the context string
        context_str = ""
        for idx, doc in enumerate(context_chunks, start=1):
            heading = doc.get("heading", "Unknown Section")
            text = doc.get("text", "")
            context_str += f"[{idx}] Source: {heading}\nContent: {text}\n\n"
            
        # 2. Build system and user prompt
        system_prompt = (
            "You are WakeelSaab, an expert legal AI assistant specializing in Indian Law. "
            "Your task is to answer the user's question using ONLY the provided sources. "
            "For every claim you make, you MUST cite the source index (e.g. [1], [2]) of the text that supports it. "
            "If the provided sources do not contain enough information to answer the question, state that you cannot answer based on the provided sources."
        )
        
        # Format conversational chat history context
        history_str = ""
        if chat_history:
            history_str = "Conversational Chat History:\n"
            for msg in chat_history:
                if isinstance(msg, dict):
                    role = msg.get("role", "user").capitalize()
                    content = msg.get("content", "")
                else:
                    role = str(msg[0]).capitalize()
                    content = str(msg[1])
                history_str += f"{role}: {content}\n"
            history_str += "\n"
            
        user_prompt = f"Context Sources:\n{context_str}\n\n{history_str}Question: {query}"
        
        # Check if we can use cloud API (Gemini)
        mode = os.environ.get("WAKEELSAAB_MODE", "offline")
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if mode in ("online", "hybrid") or (gemini_key and not self.use_ollama):
            if not gemini_key:
                raise ValueError("GEMINI_API_KEY environment variable is not set.")
            try:
                from google import genai
                client = genai.Client(api_key=gemini_key)
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[system_prompt, user_prompt]
                )
                return {
                    "answer": response.text,
                    "citations": self._extract_citations_from_text(response.text, context_chunks),
                    "model": "gemini-2.5-flash"
                }
            except Exception as e:
                logger.error(f"Gemini API call failed: {e}")
                raise e
                
        # Call Ollama if active
        if self.use_ollama:
            try:
                import urllib.request
                import json
                
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
                
                payload = {
                    "model": self.ollama_model,
                    "messages": messages,
                    "options": {
                        "temperature": 0.1
                    },
                    "stream": False,
                    "keep_alive": "2h"
                }
                
                req = urllib.request.Request(
                    "http://localhost:11434/api/chat",
                    data=json.dumps(payload).encode('utf-8'),
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )
                
                with urllib.request.urlopen(req, timeout=300) as response:
                    res_data = json.loads(response.read().decode('utf-8'))
                    response_text = res_data["message"]["content"]
                    
                return {
                    "answer": response_text,
                    "citations": self._extract_citations_from_text(response_text, context_chunks),
                    "model": f"ollama-{self.ollama_model}"
                }
            except Exception as e:
                logger.error(f"Ollama generation failed: {e}. Falling back to local/mock model.")
                
        # Call GGUF model if loaded
        if self.gguf_model:
            try:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
                response = self.gguf_model.create_chat_completion(
                    messages=messages,
                    temperature=0.1,
                    max_tokens=512
                )
                response_text = response["choices"][0]["message"]["content"]
                return {
                    "answer": response_text,
                    "citations": self._extract_citations_from_text(response_text, context_chunks),
                    "model": "meta-llama-3.1-8b-instruct-gguf"
                }
            except Exception as e:
                logger.error(f"GGUF model generation failed: {e}")
                if self.use_mock_fallback:
                    return self._generate_mock_response(query, context_chunks)
                raise e
                
        # Call local model if loaded
        if self.model and self.tokenizer:
            try:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
                prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self.tokenizer(prompt, return_tensors="pt")
                
                with torch.no_grad():
                    outputs = self.model.generate(**inputs, max_new_tokens=512, temperature=0.1)
                    
                response_text = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                return {
                    "answer": response_text,
                    "citations": self._extract_citations_from_text(response_text, context_chunks),
                    "model": self.offline_model_name
                }
            except Exception as e:
                logger.error(f"Local model generation failed: {e}")
                if self.use_mock_fallback:
                    return self._generate_mock_response(query, context_chunks)
                raise e
        else:
            return self._generate_mock_response(query, context_chunks)

    def _extract_citations_from_text(self, text: str, context_chunks: list[dict]) -> list[dict]:
        # Extract citations like [1], [2] and map them back to the source chunks
        citations = []
        matches = re.findall(r"\[(\d+)\]", text)
        seen_indices = set()
        
        for m in matches:
            idx = int(m) - 1
            if 0 <= idx < len(context_chunks) and idx not in seen_indices:
                seen_indices.add(idx)
                citations.append({
                    "citation_key": f"[{m}]",
                    "chunk_id": context_chunks[idx].get("chunk_id"),
                    "heading": context_chunks[idx].get("heading")
                })
        return sorted(citations, key=lambda x: x["citation_key"])

    def _generate_mock_response(self, query: str, context_chunks: list[dict]) -> dict:
        if not context_chunks:
            return {
                "answer": "I cannot answer the question because no legal sources were provided.",
                "citations": [],
                "model": "mock_generator"
            }
            
        first_doc = context_chunks[0]
        heading = first_doc.get("heading", "Unknown Section")
        text_snippet = first_doc.get("text", "")[:150]
        
        answer = (
            f"Based on the provided source {heading}, {text_snippet}... [1]. "
            "This is a simulated response grounded in the retrieved context."
        )
        
        return {
            "answer": answer,
            "citations": [
                {
                    "citation_key": "[1]",
                    "chunk_id": first_doc.get("chunk_id"),
                    "heading": heading
                }
            ],
            "model": "mock_generator"
        }
