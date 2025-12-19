import os
import pandas as pd
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

# -----------------------------
# CONFIG
# -----------------------------
PINECONE_API_KEY = "pcsk_51scY1_EktyqZsdPkuudxYvqPWa7KyGJSPYrWH6xC17uhm8B1MnAMnwiSDKDmNWCv7W21P"
PINECONE_ENV = "us-east-1"  # your environment
INDEX_NAME = "personality-qa"

# -----------------------------
# 1. Load CSV
# -----------------------------
df = pd.read_csv("QA_extracted_clean.csv")  # Make sure it has 'question' and 'answer' columns

def clean_text(text):
    text = str(text).strip()
    text = ' '.join(text.split())
    return text

df['question'] = df['question'].apply(clean_text)
df['answer'] = df['answer'].apply(clean_text)
df['text'] = df['question'] + " " + df['answer']

# -----------------------------
# 2. Load Hugging Face model
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# 3. Initialize Pinecone
# -----------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

# Check and create index if needed
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=PINECONE_ENV)
    )

index = pc.Index(INDEX_NAME)

# -----------------------------
# 4. Encode and upsert in batches
# -----------------------------
BATCH_SIZE = 50

for i in range(0, len(df), BATCH_SIZE):
    batch = df.iloc[i:i+BATCH_SIZE]
    texts = batch['text'].tolist()

    embeddings = model.encode(texts, show_progress_bar=True)

    vectors = [
        {
            "id": str(batch.index[j]),
            "values": embeddings[j].tolist(),
            "metadata": {
                "question": batch.iloc[j]['question'],
                "answer": batch.iloc[j]['answer']
            }
        }
        for j in range(len(batch))
    ]

    index.upsert(vectors=vectors)

print("All Q&A embeddings successfully inserted into Pinecone!")
