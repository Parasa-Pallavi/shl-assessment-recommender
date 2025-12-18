
import pandas as pd
from recommender import recommend_assessments

def recall_at_10(actual, predicted):
    return len(set(actual) & set(predicted[:10])) / len(actual)

def evaluate():
    df = pd.read_csv("data/train.csv")
    scores = []

    for _, row in df.iterrows():
        preds = recommend_assessments(row["query"])
        urls = [p["url"] for p in preds]
        actual = row["relevant_urls"].split("|")
        scores.append(recall_at_10(actual, urls))

    print("Mean Recall@10:", sum(scores)/len(scores))

if __name__ == "__main__":
    evaluate()
