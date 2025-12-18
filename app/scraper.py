import os
import requests
import pandas as pd

URL = "https://www.shl.com/api/assessment-catalog/search"

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json"
}

PAYLOAD = {
    "page": 1,
    "pageSize": 1000,
    "filters": {
        "solutionType": ["Individual Test Solutions"]
    }
}

def scrape():
    os.makedirs("data", exist_ok=True)

    response = requests.post(URL, json=PAYLOAD, headers=HEADERS)
    data = response.json()

    rows = []

    for item in data["results"]:
        rows.append({
            "name": item["name"],
            "url": "https://www.shl.com" + item["url"],
            "description": item.get("shortDescription", "")
        })

    df = pd.DataFrame(rows)
    df.to_csv("data/shl_catalog.csv", index=False)

    print("Saved", len(df), "assessments")

if __name__ == "__main__":
    scrape()
