from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# NEW: lets the React site (a different origin) call this API from the browser.
# In production replace "*" with your site URL, e.g. ["https://your-site.vercel.app"].
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("Saved-model/model.joblib")


class CarDetails(BaseModel):
    age: int
    km_k: float
    cng: int
    model: str


@app.post("/predict")
def predict(car: CarDetails):
    input_data = pd.DataFrame([{
        'Age': car.age,
        'KM_k': car.km_k,
        'CNG': car.cng,
        'Model_Alto': 1 if car.model == 'Alto' else 0,
        'Model_City IVTEC': 1 if car.model == 'City IVTEC' else 0,
        'Model_Corolla GLI': 1 if car.model == 'Corolla GLI' else 0,
        'Model_Cultus VXR': 1 if car.model == 'Cultus VXR' else 0,
        'Model_Mehran VXR': 1 if car.model == 'Mehran VXR' else 0,
    }])

    prediction = model.predict(input_data)
    return {"estimated_price_lakh": round(float(prediction[0]), 2)}
