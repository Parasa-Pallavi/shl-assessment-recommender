import pandas as pd
from app.recommender import recommend_assessments

# Load SHL test data (DO NOT MODIFY THIS FILE)
test_df = pd.read_csv("data/test.csv")

rows = []

for _, row in test_df.iterrows():
    query = row["Query"]

    recommendations = recommend_assessments(query, top_k=10)

    for rec in recommendations:
        rows.append({
            "Query": query,
            "Assessment_url": rec["assessment_url"]
        })

# Save final submission file
output_df = pd.DataFrame(rows)
output_df.to_csv("submission_predictions.csv", index=False)

print("submission_predictions.csv created successfully")
