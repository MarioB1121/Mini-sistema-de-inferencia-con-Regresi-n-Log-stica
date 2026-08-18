from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import ClientData, Prediction
from app.inference import predict_client

app = FastAPI(title="Bank Marketing Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=Prediction)
def predict(client: ClientData):
    try:
        result = predict_client(client.model_dump())
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))