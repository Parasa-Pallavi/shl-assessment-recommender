import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import pandas as pd

_model = None
_embeddings = None
_df = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def load_data():
    global _embeddings, _df
    if _embeddings is None or _df is None:
        with open("embeddings/catalog_embeddings.pkl", "rb") as f:
            _embeddings = pickle.load(f)
        _df = pd.read_csv("data/shl_catalog.csv")


def recommend_assessments(query, top_k=10):
    model = get_model()
    load_data()

    query_embedding = model.encode([query])
    similarities = cosine_similarity(query_embedding, _embeddings)[0]

    top_indices = similarities.argsort()[-top_k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "assessment_url": _df.iloc[idx]["Assessment_url"],
            "score": float(similarities[idx])
        })

    return results
