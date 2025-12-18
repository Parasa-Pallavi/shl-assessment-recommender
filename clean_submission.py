import pandas as pd

df = pd.read_csv("submission_predictions.csv")

# Remove duplicate URLs per query
df = df.drop_duplicates(subset=["Query", "Assessment_url"])

# Keep only top 10 per query
df = df.groupby("Query").head(10)

df.to_csv("submission_predictions_final.csv", index=False)

print("submission_predictions_final.csv created")
