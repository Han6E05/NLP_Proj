from llama_cpp import Llama

model_path = r"E:\Python\works\NLP_Proj\Phi-3.5-mini-instruct-Q5_K_M.gguf"

llm = Llama(
    model_path=model_path,
    n_ctx=4096,
    n_threads=6,
    n_gpu_layers=0,
)

# RAG prompt
context = "The Eiffel Tower is located in Paris and built in 1889."
question = "Where is the Eiffel Tower?"

prompt = f"""
You are an assistant. Use the context below to answer the question.

Context:
{context}

Question: {question}

Answer:
"""

resp = llm(prompt, max_tokens=200)

print(resp["choices"][0]["text"])

llm.close()
