from contextlib import asynccontextmanager
from pathlib import Path
import pickle

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import os

model_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_pipeline
    model_path = Path(os.getenv("MODEL_PATH", "/app/models/model.pkl"))

    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена по пути: {model_path}")

    print(f"Загрузка модели из {model_path}...")
    with open(model_path, "rb") as f:
        model_pipeline = pickle.load(f)
    print("Модель успешно загружена!")

    yield

    print("Остановка сервера...")
    model_pipeline = None


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="API для предсказания цены на жилье Airbnb",
    lifespan=lifespan
)

class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/")
def read_root():
    return {"message": "API is running. Use POST /predict to get a prediction."}


@app.post("/predict")
def predict_price(features: ListingFeatures):
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Модель еще не загружена")

    input_data = pd.DataFrame([features.model_dump()])

    try:
        prediction = model_pipeline.predict(input_data)[0]

        return {
            "predicted_price": round(float(prediction), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка при предсказании: {str(e)}")
