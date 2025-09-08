"""api/app.py
A minimal FastAPI app to serve the trained model.
Run: uvicorn app:app --reload --port 8000 (from within api directory)
"""
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title='Fraud Detector Demo')

class Txn(BaseModel):
    user_id: int
    merchant_id: int
    amount: float
    hour: int
    is_international: int
    device_type: str

model = joblib.load('../models/fraud_detector.joblib')

@app.get('/')
def root():
    return {'status':'ok', 'info':'Simple fraud detector demo'}

@app.post('/predict')
def predict(txn: Txn):
    df = pd.DataFrame([txn.dict()])
    df['amount_log'] = pd.Series([pd.np.log1p(txn.amount)])  # small warning about pandas.np
    df = df.drop(columns=['amount'])
    proba = model.predict_proba(df)[0,1]
    label = int(proba>0.5)
    return {'fraud_probability': float(proba), 'fraud_label': label}
