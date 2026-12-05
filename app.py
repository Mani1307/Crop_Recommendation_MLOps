import joblib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Crop Recommendation API")

# Load trained model and encoder
model = joblib.load("artifacts/crop_model.pkl")
label_encoder = joblib.load("artifacts/label_encoder.pkl")


class CropInput(BaseModel):
    nitrogen: float
    phosphorus: float
    potassium: float
    temperature_c: float
    rainfall_mm: float
    soil_ph: float
    humidity_pct: float


@app.get("/")
def home():
    return {"message": "Crop Recommendation API is running"}


@app.post("/predict")
def predict_crop(data: CropInput):

    input_data = np.array([[
        data.nitrogen,
        data.phosphorus,
        data.potassium,
        data.temperature_c,
        data.rainfall_mm,
        data.soil_ph,
        data.humidity_pct
    ]])

    prediction = model.predict(input_data)

    crop_name = label_encoder.inverse_transform(prediction)[0]

    return {"recommended_crop": crop_name}