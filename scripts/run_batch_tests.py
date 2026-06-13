import os
import sys
import time
import json
import urllib.request
import re
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from indexing.pipeline import VectorIndex
from embeddings.pipeline import EmbeddingGenerator
from retrieval.pipeline import HybridRetriever
from reranking.pipeline import CrossEncoderReranker
from generation.pipeline import GroundedGenerator

# Default execution mode for RAG pipeline ("offline", "online", "hybrid")
EXECUTION_MODE = "hybrid"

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

def load_env():
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.strip().startswith("#"):
                parts = line.split("=", 1)
                if len(parts) == 2:
                    os.environ[parts[0].strip()] = parts[1].strip()

def load_questions_from_file() -> list[str]:
    # Search in multiple potential paths
    possible_paths = [
        Path("manual_tests/questions.txt"),
        Path("manual_tests/questions"),
        Path("questions.txt"),
        Path("questions"),
        Path("../manual_tests/questions.txt"),
        Path("scripts/questions.txt")
    ]
    
    questions_file = None
    for p in possible_paths:
        if p.exists():
            questions_file = p
            break
            
    if not questions_file:
        print("Warning: questions file not found. Falling back to default list.")
        return [
            "Do I have a fundamental right to access high-speed internet under the Indian Constitution?",
            "If I am arrested by the police, does the Constitution give me the right to remain completely silent during questioning?",
            "Is the right to marry a person of my choice a fundamental right in India?",
            "Does the right to equality mean the government is legally banned from reserving college seats or jobs for specific castes?",
            "Can I file a Supreme Court petition if the government illegally takes away my private land, since property is a fundamental right?",
            "do i have the fundamental right on myself, if yes, does that include i decide whether i live or die?"
        ]
        
    print(f"Loading questions from: {questions_file.resolve()}")
    content = questions_file.read_text(encoding="utf-8")
    questions = []
    
    # Extract sequentially using regex for "1. Question Text"
    pattern = re.compile(r"^\s*\d+\.\s*(.*)$")
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        match = pattern.match(line)
        if match:
            q_text = match.group(1).strip()
            # Strip surrounding quotes
            q_text = q_text.strip('"').strip("'").strip()
            if q_text:
                questions.append(q_text)
                
    return questions

def reformulate_query(query: str, chat_history: list = None) -> str:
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
    
    mode = os.environ.get("WAKEELSAAB_MODE", "offline")
    if mode == "online":
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if gemini_key:
            try:
                from google import genai
                client = genai.Client(api_key=gemini_key)
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[SYSTEM_REFORMULATE, f"{prompt}\nOutput:"]
                )
                reformulated = response.text.strip()
                if reformulated.lower().startswith("output:"):
                    reformulated = reformulated[7:].strip()
                return reformulated if reformulated else query
            except Exception as e:
                print(f"Query reformulation failed: {e}")
                return query

    # Offline/hybrid: Ollama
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
            return reformulated
    except Exception as e:
        print(f"Query reformulation failed: {e}")
        return query

def main():
    load_env()
    # Force use of configured EXECUTION_MODE
    os.environ["WAKEELSAAB_MODE"] = EXECUTION_MODE
    print(f"Running batch tests in WAKEELSAAB_MODE={EXECUTION_MODE}")
    
    db_path = "data/indexes/wakeelsaab.db"
    if not os.path.exists(db_path):
        print(f"Error: Database not found at {db_path}. Please run index_documents.py first.")
        sys.exit(1)
        
    index = VectorIndex(db_path=db_path)
    embedding_gen = EmbeddingGenerator(use_mock_fallback=True)
    retriever = HybridRetriever(index=index, embedding_generator=embedding_gen)
    reranker = CrossEncoderReranker(use_mock_fallback=True)
    generator = GroundedGenerator(use_mock_fallback=False)
    
    questions = load_questions_from_file()
    
    output_lines = []
    
    banner = "="*80 + "\n WAKEEL SAAB - RAG PIPELINE BATCH TEST RESULTS\n" + "="*80 + "\n\n"
    output_lines.append(banner)
    print(banner)
    
    for idx, q in enumerate(questions, start=1):
        print(f"Processing Question {idx}/{len(questions)}: '{q}'...")
        
        # 1. Reformulate query with time tracking
        t_ref_start = time.time()
        reconstructed = reformulate_query(q)
        t_ref_end = time.time()
        ref_latency = t_ref_end - t_ref_start
        
        # 2. Retrieve with time tracking
        t_ret_start = time.time()
        retrieved_docs = retriever.retrieve(reconstructed, limit=15)
        t_ret_end = time.time()
        ret_latency = t_ret_end - t_ret_start
        
        # 3. Rerank with time tracking
        t_rer_start = time.time()
        reranked_docs = reranker.rerank(reconstructed, retrieved_docs)
        top_3 = reranked_docs[:3]
        t_rer_end = time.time()
        rer_latency = t_rer_end - t_rer_start
        
        # Map reranked top 3 chunks to their original retrieval ranks
        retrieved_ids = [doc["chunk_id"] for doc in retrieved_docs]
        top_3_promotions = []
        for doc in top_3:
            cid = doc["chunk_id"]
            orig_rank = retrieved_ids.index(cid) + 1 if cid in retrieved_ids else "N/A"
            top_3_promotions.append((cid, orig_rank))
        
        # 4. Generate LLM inputs
        context_str = ""
        for c_idx, doc in enumerate(top_3, start=1):
            heading = doc.get("heading", "Unknown Section")
            text = doc.get("text", "")
            context_str += f"[{c_idx}] Source: {heading}\nContent: {text}\n\n"
            
        system_prompt = (
            "You are WakeelSaab, an expert legal AI assistant specializing in Indian Law. "
            "Your task is to answer the user's question using ONLY the provided sources. "
            "For every claim you make, you MUST cite the source index (e.g. [1], [2]) of the text that supports it. "
            "If the provided sources do not contain enough information to answer the question, state that you cannot answer based on the provided sources."
        )
        user_prompt = f"Context Sources:\n{context_str}\n\nQuestion: {q}"
        
        # 5. Generate LLM answer with time tracking
        t_gen_start = time.time()
        try:
            result = generator.generate(q, top_3)
            answer = result.get("answer", "No answer generated.")
        except Exception as e:
            answer = f"Error during generation: {e}"
        t_gen_end = time.time()
        gen_latency = t_gen_end - t_gen_start
        
        total_latency = ref_latency + ret_latency + rer_latency + gen_latency
        
        # Estimate tokens (words * 1.3 rule of thumb)
        q_tokens = int(len(q.split()) * 1.3)
        re_tokens = int(len(reconstructed.split()) * 1.3)
        context_tokens = int(len(context_str.split()) * 1.3)
        system_prompt_tokens = int(len(system_prompt.split()) * 1.3)
        user_prompt_tokens = int(len(user_prompt.split()) * 1.3)
        answer_tokens = int(len(answer.split()) * 1.3)
        total_input_tokens = system_prompt_tokens + user_prompt_tokens
        
        # Format logging details
        block = f"QUESTION {idx}: {q}\n"
        block += f"LLM RECONSTRUCTED QUERY: {reconstructed}\n\n"
        
        block += "--- PERFORMANCE TRACE & LATENCY METRICS ---\n"
        block += f"Query Reformulation: {ref_latency:.4f}s\n"
        block += f"Database Retrieval:  {ret_latency:.4f}s (Fetched {len(retrieved_docs)} candidates)\n"
        block += f"Reranking (CrossEnc): {rer_latency:.4f}s\n"
        block += f"LLM Answer Generation: {gen_latency:.4f}s\n"
        block += f"Total RAG Latency:   {total_latency:.4f}s\n\n"
        
        block += "--- TOKEN COUNT ESTIMATES (Heuristic: 1.3 * word count) ---\n"
        block += f"User Raw Query:       {q_tokens} tokens\n"
        block += f"Reconstructed Query:  {re_tokens} tokens\n"
        block += f"Context Text (Top 3): {context_tokens} tokens\n"
        block += f"Total LLM Input:      {total_input_tokens} tokens\n"
        block += f"LLM Output (Answer):  {answer_tokens} tokens\n\n"
        
        block += "--- RETRIEVED CHUNKS WITH ORIGINAL BM25/VECTOR COMBINED RANKINGS ---\n"
        for r_idx, doc in enumerate(retrieved_docs, start=1):
            block += f"Rank {r_idx} | ID: {doc['chunk_id']} | Score: {doc['score']:.4f} | Heading: {doc['heading']}\n"
        block += "\n"
        
        block += "--- RERANKED CHUNKS OUTPUT (TOP 3 INPUT TO GENERATOR) ---\n"
        for rr_idx, doc in enumerate(top_3, start=1):
            cid = doc['chunk_id']
            orig_rank = next((item[1] for item in top_3_promotions if item[0] == cid), "N/A")
            block += f"Rank {rr_idx} (Original Retrieval Rank: {orig_rank}) | ID: {cid} | Score: {doc['score']:.4f} | Heading: {doc['heading']}\n"
            block += f"Snippet: {doc['text'][:250]}...\n\n"
            
        block += "--- INPUT TO THE LLM ---\n"
        block += f"SYSTEM PROMPT:\n{system_prompt}\n\n"
        block += f"USER PROMPT:\n{user_prompt}\n\n"
        
        block += "--- LLM RESPONSE ---\n"
        block += f"{answer}\n"
        block += "="*80 + "\n\n"
        
        output_lines.append(block)
        
    full_output = "".join(output_lines)
    
    # Save to timestamped file in manual_tests/test_results
    timestamp = time.strftime("%Y_%m_%d_%H_%M_%S")
    results_dir = Path("manual_tests/test_results")
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamped_file = results_dir / f"{timestamp}.txt"
    timestamped_file.write_text(full_output, encoding="utf-8")
    print(f"\nSaved test results to {timestamped_file.resolve()}")
    
    # Save to standard local folder
    local_file = Path("rag_test_results.txt")
    local_file.write_text(full_output, encoding="utf-8")
    print(f"Saved local results to {local_file.resolve()}")
    
    # Save to artifact folder
    artifact_dir = Path(r"C:\Users\learn\.gemini\antigravity-ide\brain\5138f6c6-07e4-4b65-84ce-5aa28489d654")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_file = artifact_dir / "rag_test_results.txt"
    artifact_file.write_text(full_output, encoding="utf-8")
    print(f"Saved artifact results to {artifact_file.resolve()}")
    
    index.close()

if __name__ == "__main__":
    main()
