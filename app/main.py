
from fastapi import FastAPI
from pydantic import BaseModel
from app.recommender import recommend_assessments

app = FastAPI()

class Query(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/recommend")
def recommend(q: Query):
    return {"recommended_assessments": recommend_assessments(q.query)}
