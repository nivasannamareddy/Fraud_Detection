# api/app.py
# Production-ready FastAPI endpoint for real-time fraud scoring

from contextlib import asynccontextmanager
import uuid
import logging
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

# ─── Load model and scaler at startup ────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "outputs/xgb_tuned.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "outputs/scaler.pkl")
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.05"))

from dataclasses import dataclass, field
from typing import Any

@dataclass
class AppState:
    model: Any = None
    scaler: Any = None

state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state.model = joblib.load(MODEL_PATH)
        state.scaler = joblib.load(SCALER_PATH)
        print("Model and scaler loaded successfully.")
    except FileNotFoundError as e:
        print(f"Warning: {e}. Run the training pipeline first.")
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud scoring using XGBoost",
    version="1.0.0",
    lifespan=lifespan
)


# ─── Request / Response Schemas ──────────────────────────────────────────────

class TransactionRequest(BaseModel):
    """
    Input: raw transaction data.
    V1–V28 are PCA-anonymized features from the original dataset.
    Amount and Time are raw values — we scale them server-side.
    """
    Time: float = Field(..., description="Seconds elapsed since first transaction")
    Amount: float = Field(..., ge=0, description="Transaction amount in USD")
    V1: float; V2: float; V3: float; V4: float; V5: float
    V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float
    threshold: Optional[float] = Field(
        DEFAULT_THRESHOLD,
        ge=0.01,
        le=0.99,
        description="Classification threshold. Defaults to the cost-optimized production threshold.",
    )


class FraudResponse(BaseModel):
    request_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    threshold_used: float
    message: str


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": state.model is not None}


@app.post("/predict", response_model=FraudResponse)
def predict_fraud(transaction: TransactionRequest):
    """
    Score a single transaction for fraud probability.
    Threshold defaults to the cost-optimized production setting (0.05).
    """
    request_id = str(uuid.uuid4())

    if state.model is None or state.scaler is None:
        logger.error(f"[{request_id}] Model not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded. Run training pipeline first.")

    data = transaction.model_dump()
    threshold = data.pop("threshold")

    # Scale Amount and Time
    scaled_inputs = pd.DataFrame(
        [[data["Amount"], data["Time"]]],
        columns=["Amount", "Time"],
    )
    scaled = state.scaler.transform(scaled_inputs)[0]

    # Engineer same features as training
    amount_log = np.log1p(data['Amount'])
    hour = (data['Time'] % 86400) / 3600

    v_features = [data[f'V{i}'] for i in range(1, 29)]
    feature_vector = v_features + [amount_log, hour, scaled[0], scaled[1]]
    feature_names = [f'V{i}' for i in range(1, 29)] + ['Amount_log', 'Hour', 'Amount_scaled', 'Time_scaled']

    X = pd.DataFrame([feature_vector], columns=feature_names)

    fraud_prob = float(state.model.predict_proba(X)[0][1])
    if np.isnan(fraud_prob) or np.isinf(fraud_prob):
        logger.error(f"[{request_id}] Model returned invalid probability: {fraud_prob}")
        raise HTTPException(status_code=500, detail="Model returned invalid prediction.")
    is_fraud = fraud_prob >= threshold

    if fraud_prob >= 0.8:
        risk_level = "CRITICAL"
    elif fraud_prob >= 0.5:
        risk_level = "HIGH"
    elif fraud_prob >= 0.3:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    logger.info(
        f"[{request_id}] amount={data['Amount']:.2f} "
        f"prob={fraud_prob:.4f} risk={risk_level} fraud={is_fraud} threshold={threshold}"
    )

    return FraudResponse(
        request_id=request_id,
        fraud_probability=round(fraud_prob, 4),
        is_fraud=is_fraud,
        risk_level=risk_level,
        threshold_used=threshold,
        message="Transaction flagged for review." if is_fraud else "Transaction appears legitimate."
    )


@app.post("/predict/batch")
def predict_batch(transactions: list[TransactionRequest]):
    """Score multiple transactions in one call — for batch processing pipelines."""
    return [predict_fraud(t) for t in transactions]


# ─── Run locally ─────────────────────────────────────────────────────────────
# uvicorn api.app:app --reload --port 8000
