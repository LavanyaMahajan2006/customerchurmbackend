from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model.pkl")

class CustomerData(BaseModel):
    Age: int
    Gender: str
    Tenure: int
    Usage_Frequency: int
    Support_Calls: int
    Payment_Delay: int
    Subscription_Type: str
    Contract_Length: str
    Total_Spend: float
    Last_Interaction: int

@app.get("/")
def home():
    return {"message": "Customer Churn API Running"}

@app.post("/predict")
def predict(data: CustomerData):

    gender_map = {
        "Female": 0,
        "Male": 1
    }

    sub_map = {
        "Basic": 0,
        "Premium": 1,
        "Standard": 2
    }

    contract_map = {
        "Annual": 0,
        "Monthly": 1,
        "Quarterly": 2
    }

    df = pd.DataFrame([{
        "Age": data.Age,
        "Gender": gender_map[data.Gender],
        "Tenure": data.Tenure,
        "Usage Frequency": data.Usage_Frequency,
        "Support Calls": data.Support_Calls,
        "Payment Delay": data.Payment_Delay,
        "Subscription Type": sub_map[data.Subscription_Type],
        "Contract Length": contract_map[data.Contract_Length],
        "Total Spend": data.Total_Spend,
        "Last Interaction": data.Last_Interaction
    }])

    prediction = model.predict(df)[0]

    return {
        "prediction": int(prediction)
    }
