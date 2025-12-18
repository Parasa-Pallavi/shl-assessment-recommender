import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("embeddings/catalog_embeddings.pkl", "rb") as f:
    catalog_df, catalog_embeddings = pickle.load(f)

def recommend_assessments(query, top_k=10):
    query_emb = model.encode([query])
    scores = cosine_similarity(query_emb, catalog_embeddings)[0]

    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_idx:
        results.append({
            "assessment_url": catalog_df.iloc[idx]["Assessment_url"]
        })

    return results
