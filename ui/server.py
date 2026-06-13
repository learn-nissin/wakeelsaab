import os
import sys
import time
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from indexing.pipeline import VectorIndex
from embeddings.pipeline import EmbeddingGenerator
from retrieval.pipeline import HybridRetriever
from reranking.pipeline import CrossEncoderReranker
from generation.pipeline import GroundedGenerator
from observability.pipeline import QueryTrace

# Load .env file if present
def load_env():
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.strip().startswith("#"):
                parts = line.split("=", 1)
                if len(parts) == 2:
                    os.environ[parts[0].strip()] = parts[1].strip()

load_env()

SYSTEM_REFORMULATE = """You are a legal search query optimizer for a database containing only the raw text of the Constitution of India. 
Your job is to convert conversational user questions into dense, high-impact legal search keywords.

CRITICAL RULES:
1. Strip all conversational fluff ('do I have', 'can the government', 'is it allowed', 'if yes').
2. APPEND underlying legal concepts and synonyms that appear in constitutional text (e.g., map 'silent' to 'self incrimination', map 'marry' to 'personal liberty', map 'internet' to 'expression profession').
3. Do NOT guess or invent article numbers unless the user explicitly mentions an article number in their question.
4. Output ONLY the clean keywords separated by spaces. No chat, no punctuation, no explanations.

Input: do i have a fundamental right to access high-speed internet under the constitution?
Output: internet access high speed communication freedom speech expression trade profession

Input: if i am arrested by the police, does the constitution give me the right to remain completely silent during questioning?
Output: arrested police custody right remain silent self incrimination witness compelled protection

Input: is the right to marry a person of my choice a fundamental right in India?
Output: right marry marriage choice spouse personal liberty life dignity equality non discrimination

Input: can the government legally ban or restrict reserving college seats or jobs for specific castes?
Output: equality opportunity public employment reservation backward class scheduled caste tribe admission educational institutions discrimination"""

def reformulate_query_online(query: str, chat_history: list = None) -> str:
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        return reformulate_query_offline(query, chat_history)
    try:
        from google import genai
        client = genai.Client(api_key=gemini_key)
        
        # Build prompt with history
        history_context = ""
        if chat_history:
            history_context = "Conversation History:\n"
            for msg in chat_history:
                if isinstance(msg, dict):
                    role = msg.get("role", "user").capitalize()
                    content = msg.get("content", "")
                else:
                    role = str(msg[0]).capitalize()
                    content = str(msg[1])
                history_context += f"{role}: {content}\n"
            history_context += "\n"
            
        prompt = f"{history_context}Current User Question to Reformulate: {query}"
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[SYSTEM_REFORMULATE, f"{prompt}\nOutput:"]
        )
        reformulated = response.text.strip()
        if reformulated.lower().startswith("output:"):
            reformulated = reformulated[7:].strip()
        return reformulated if reformulated else query
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Online query reformulation failed: {e}. Falling back to offline.")
        return reformulate_query_offline(query, chat_history)

def reformulate_query_offline(query: str, chat_history: list = None) -> str:
    import urllib.request
    import json
    
    # Build prompt with history
    history_context = ""
    if chat_history:
        history_context = "Conversation History:\n"
        for msg in chat_history:
            if isinstance(msg, dict):
                role = msg.get("role", "user").capitalize()
                content = msg.get("content", "")
            else:
                role = str(msg[0]).capitalize()
                content = str(msg[1])
            history_context += f"{role}: {content}\n"
        history_context += "\n"
        
    prompt = f"{history_context}Current User Question to Reformulate: {query}"
    
    payload = {
        "model": "llama3.1:latest",
        "messages": [
            {"role": "system", "content": SYSTEM_REFORMULATE},
            {"role": "user", "content": f"{prompt}\nOutput:"}
        ],
        "options": {"temperature": 0.0},
        "stream": False,
        "keep_alive": "2h"
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode('utf-8'),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            reformulated = res_data["message"]["content"].strip()
            if reformulated.lower().startswith("output:"):
                reformulated = reformulated[7:].strip()
            return reformulated if reformulated else query
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"Query reformulation failed: {e}")
        return query

app = FastAPI(title="WakeelSaab Legal AI Server")

# Initialize RAG components
db_path = "data/indexes/wakeelsaab.db"
if not os.path.exists(db_path):
    raise FileNotFoundError(f"Database not found at {db_path}. Please run indexing script first.")

# Single connections/generators shared globally
index = VectorIndex(db_path=db_path)
embedding_gen = EmbeddingGenerator(use_mock_fallback=True)
retriever = HybridRetriever(index=index, embedding_generator=embedding_gen)
reranker = CrossEncoderReranker(use_mock_fallback=True)
generator = GroundedGenerator(use_mock_fallback=False)

class ChatRequest(BaseModel):
    message: str
    history: list = []  # list of [role, content] pairs

@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Empty query message.")

    trace = QueryTrace(query=req.message)
    
    try:
        # Perform query reformulation if the query is conversational (more than 3 words)
        mode = os.environ.get("WAKEELSAAB_MODE", "offline")
        search_query = req.message
        if len(req.message.split()) > 3:
            if mode == "online":
                search_query = reformulate_query_online(req.message, req.history)
            else:
                search_query = reformulate_query_offline(req.message, req.history)
            import logging
            logging.getLogger(__name__).info(f"Original query: '{req.message}' -> Reformulated search query: '{search_query}'")

        # 1. Retrieve (limit 15 for hybrid fusion)
        t0 = time.time()
        retrieved_docs = retriever.retrieve(
            search_query, 
            limit=15
        )
        trace.log_retrieval(count=len(retrieved_docs), elapsed=time.time() - t0)
        
        # 2. Rerank
        t1 = time.time()
        reranked_docs = reranker.rerank(req.message, retrieved_docs)
        generation_context = reranked_docs[:3]
        trace.log_reranking(count=len(generation_context), elapsed=time.time() - t1)
        
        # 3. Generate grounded answer
        t2 = time.time()
        result = generator.generate(req.message, generation_context, chat_history=req.history)
        trace.log_generation(
            model=result.get("model", "unknown"),
            citations_count=len(result.get("citations", [])),
            elapsed=time.time() - t2
        )
        
        trace_data = trace.finalize()
        
        # Extract cited chunk IDs for UI reference
        citations = result.get("citations", [])
        
        return {
            "answer": result.get("answer"),
            "citations": citations,
            "trace": trace_data
        }
        
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"Error in RAG pipeline: {e}", exc_info=True)
        return {
            "answer": f"Error in RAG pipeline: {str(e)}\n\nPlease check that the local LLM is running in Ollama (e.g., `ollama run llama3.1`) or your Gemini API key is valid in `.env`.",
            "citations": [],
            "trace": trace.finalize()
        }

# Redirect root to index.html
@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")

# Mount static directory
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

@app.on_event("shutdown")
def shutdown_event():
    index.close()
