# file: pinecone_rag.py
import os
import traceback
import pandas as pd
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from llama_cpp import Llama

# ===========================
# CONFIGURATION
# ===========================
MODEL_PATH = r"E:\Python\works\NLP_Proj\Phi-3.5-mini-instruct-Q5_K_M.gguf"
PINECONE_API_KEY = "pcsk_51scY1_EktyqZsdPkuudxYvqPWa7KyGJSPYrWH6xC17uhm8B1MnAMnwiSDKDmNWCv7W21P"
INDEX_NAME = "personality-qa"

# ===========================
# LOAD LOCAL GGUF MODEL
# ===========================
print("[INFO] Loading local GGUF model...")

try:
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=4096,
        n_threads=6,
        n_gpu_layers=0,  # if GPU, set e.g. n_gpu_layers=20
    )
    print("[INFO] LLM loaded successfully.")
except Exception as e:
    print("[ERROR] Failed to load GGUF model:")
    print(traceback.format_exc())
    raise SystemExit()

# Small test
test = llm("Hello!", max_tokens=20)
print("[LLM Test] =>", test["choices"][0]["text"].strip())

# ===========================
# EMBEDDINGS
# ===========================
print("[INFO] Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed(text: str):
    """Convert text into vector."""
    return embed_model.encode([text], show_progress_bar=False)[0].tolist()


# ===========================
# PINECONE INITIALIZATION
# ===========================
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)
print(f"[INFO] Connected to Pinecone index: {INDEX_NAME}")


# ===========================
# 1. SEMANTIC SEARCH
# ===========================
def semantic_search(query: str, top_k: int = 5):
    vector = embed(query)

    try:
        response = index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            include_values=False,
        )
    except Exception as e:
        print("[ERROR] Pinecone search failed:")
        print(traceback.format_exc())
        return []

    results = []
    for match in response.matches:
        results.append({
            "id": match.id,
            "score": match.score,
            "metadata": match.metadata or {}
        })

    return results


# ===========================
# 2. SIMPLE QA FROM INDEX
# ===========================
def answer_from_index(query: str, top_k: int = 5):
    results = semantic_search(query, top_k)
    if not results:
        return {
            "query": query,
            "answer": None,
            "sources": [],
            "raw": []
        }

    top = results[0]["metadata"]
    answer = (
            top.get("answer") or
            top.get("text") or
            None
    )

    return {
        "query": query,
        "answer": answer,
        "sources": [r["metadata"] for r in results],
        "raw": results,
    }


# ===========================
# 3. RAG — BUILD PROMPT
# ===========================
def build_prompt(query: str, top_k: int = 5, max_chars: int = 2000):
    results = semantic_search(query, top_k)

    context = ""
    for r in results:
        q = r["metadata"].get("question", "")
        a = r["metadata"].get("answer", "")
        context_piece = f"Q: {q}\nA: {a}\n\n"
        context += context_piece

        if len(context) > max_chars:
            context = context[:max_chars]
            break

    prompt = f"""
You are a normal person. Use ONLY the retrieved knowledge to answer the user's question.

Retrieved knowledge:
{context}

User question: {query}

Final answer (short and direct):
"""
    return prompt.strip()


# ===========================
# 4. RAG — GENERATE WITH LLM
# ===========================
def rag_answer(query: str, top_k: int = 5, max_tokens: int = 200):
    prompt = build_prompt(query, top_k)

    output = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    answer = output["choices"][0]["text"].strip()

    return {
        "query": query,
        "prompt": prompt,
        "answer": answer,
    }


# ===========================
# 5. ADMIN UTILS
# ===========================
def describe_index():
    try:
        return index.describe_index_stats()
    except Exception as e:
        return {"error": str(e)}


def upsert_one(id: str, question: str, answer: str):
    metadata = {"question": question, "answer": answer, "text": answer}
    vector = embed(question + " " + answer)

    index.upsert(vectors=[
        {"id": id, "values": vector, "metadata": metadata}
    ])
    return True


def delete_vector(id: str):
    index.delete(ids=[id])
    return True


# ===========================
# MAIN TEST
# ===========================
if __name__ == "__main__":
    query = "what do you like for fun?"

    print("\n=== SIMPLE RETRIEVAL ===")
    ans = answer_from_index(query)
    print(ans)

    print("\n=== RAG ANSWER ===")
    rag = rag_answer(query)
    print(rag["answer"])

    print("\n=== PINECONE INDEX STATS ===")
    print(describe_index())

    # Proper shutdown avoids destructor crash
    llm.close()
    print("[INFO] LLM closed cleanly.")
