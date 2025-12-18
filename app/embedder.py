import os
import pickle
import pandas as pd
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def build_embeddings():
    os.makedirs("embeddings", exist_ok=True)

    # READ SHL TRAIN FILE (unchanged)
    df = pd.read_csv("data/shl_catalog.csv")

    # Build catalog from unique assessment URLs
    catalog = (
        df[["Assessment_url"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    texts = catalog["Assessment_url"].tolist()
    embeddings = model.encode(texts, show_progress_bar=True)

    with open("embeddings/catalog_embeddings.pkl", "wb") as f:
        pickle.dump((catalog, embeddings), f)

    print(f"Embeddings created for {len(catalog)} assessments")

if __name__ == "__main__":
    build_embeddings()
