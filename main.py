"""
main.py  —  Auction Price Prediction API
Run: uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
import numpy as np
import pandas as pd
import joblib
import os

# ── Load artifacts at startup ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_artifact(name: str):
    path = os.path.join(BASE_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Artifact '{name}' not found. Run 'python train.py' first."
        )
    return joblib.load(path)

model          = load_artifact("best_auction_model.pkl")
scaler         = load_artifact("auction_scaler.pkl")
feature_cols   = load_artifact("feature_columns.pkl")
label_encoders = load_artifact("label_encoders.pkl")

ITEM_CLASSES  = label_encoders["item"]["classes"]
ATYPE_CLASSES = label_encoders["auction_type"]["classes"]
LE_ITEM       = label_encoders["item"]["encoder"]
LE_ATYPE      = label_encoders["auction_type"]["encoder"]

# Case-insensitive lookup dicts
_ITEM_LOOKUP  = {c.lower(): c for c in ITEM_CLASSES}
_ATYPE_LOOKUP = {c.lower(): c for c in ATYPE_CLASSES}

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Auction Price Prediction API",
    description=(
        "Predicts the final auction price from bid-level features. "
        "Built on a Gradient Boosting model trained on the eBay auction dataset."
    ),
    version="1.0.0",
)

# ── Request / Response models ─────────────────────────────────────────────────
class BidRecord(BaseModel):
    """
    A single bid event in an auction.
    Supply all bids for an auction together; the API aggregates them
    exactly the way the training pipeline did.
    """
    bid:          float          = Field(..., gt=0, description="Bid amount in USD")
    bidtime:      float          = Field(..., ge=0, description="Time of bid (days since auction start)")
    bidderrate:   Optional[float] = Field(None, ge=0, description="Bidder reputation rating (nullable)")
    openbid:      float          = Field(..., ge=0, description="Opening/reserve bid price in USD")
    item:         str            = Field(..., description=f"Item category. One of: {ITEM_CLASSES}")
    auction_type: str            = Field(..., description=f"Auction type. One of: {ATYPE_CLASSES}")

    @field_validator("item")
    @classmethod
    def validate_item(cls, v: str) -> str:
        canonical = _ITEM_LOOKUP.get(v.strip().lower())
        if canonical is None:
            raise ValueError(f"item must be one of {ITEM_CLASSES}. Got: '{v}'")
        return canonical

    @field_validator("auction_type")
    @classmethod
    def validate_auction_type(cls, v: str) -> str:
        canonical = _ATYPE_LOOKUP.get(v.strip().lower())
        if canonical is None:
            raise ValueError(f"auction_type must be one of {ATYPE_CLASSES}. Got: '{v}'")
        return canonical


class PredictionRequest(BaseModel):
    """Send a list of bid records belonging to ONE auction."""
    bids: List[BidRecord] = Field(..., min_length=1, description="All bids for the auction (at least 1)")


class PredictionResponse(BaseModel):
    predicted_price:   float
    model_used:        str
    num_bids_received: int
    features_used:     dict


class DirectPredictRequest(BaseModel):
    """Supply pre-aggregated statistics directly."""
    num_bids:         int   = Field(..., ge=1)
    max_bid:          float = Field(..., gt=0)
    min_bid:          float = Field(..., gt=0)
    mean_bid:         float = Field(..., gt=0)
    bid_std:          float = Field(0.0,  ge=0)
    last_bid:         float = Field(..., gt=0)
    first_bid:        float = Field(..., gt=0)
    avg_bidderrate:   float = Field(..., ge=0)
    max_bidderrate:   float = Field(..., ge=0)
    auction_duration: float = Field(..., ge=0)
    openbid:          float = Field(..., ge=0)
    bid_range:        float = Field(..., ge=0)
    bid_acceleration: float = Field(...)
    bids_per_hour:    float = Field(..., ge=0)
    item:             str   = Field(..., description=f"One of: {ITEM_CLASSES}")
    auction_type:     str   = Field(..., description=f"One of: {ATYPE_CLASSES}")

    @field_validator("item")
    @classmethod
    def validate_item(cls, v: str) -> str:
        canonical = _ITEM_LOOKUP.get(v.strip().lower())
        if canonical is None:
            raise ValueError(f"item must be one of {ITEM_CLASSES}")
        return canonical

    @field_validator("auction_type")
    @classmethod
    def validate_auction_type(cls, v: str) -> str:
        canonical = _ATYPE_LOOKUP.get(v.strip().lower())
        if canonical is None:
            raise ValueError(f"auction_type must be one of {ATYPE_CLASSES}")
        return canonical


# ── Internal helpers ──────────────────────────────────────────────────────────
def _predict_from_feature_dict(feat: dict) -> float:
    """Apply scaler → model → inverse log1p. Returns price in USD."""
    row = pd.DataFrame([feat])[feature_cols]
    row_scaled = pd.DataFrame(scaler.transform(row), columns=feature_cols)
    log_pred   = model.predict(row_scaled)[0]
    return float(np.expm1(log_pred))


def _aggregate_bids(bids: List[BidRecord]) -> dict:
    """Replicate the notebook's groupby aggregation logic."""
    bids_sorted  = sorted(bids, key=lambda b: b.bidtime)
    bid_amounts  = [b.bid     for b in bids_sorted]
    bidtimes     = [b.bidtime for b in bids_sorted]
    bidderrates  = [b.bidderrate for b in bids_sorted if b.bidderrate is not None]

    num_bids         = len(bids_sorted)
    max_bid          = max(bid_amounts)
    min_bid          = min(bid_amounts)
    mean_bid         = float(np.mean(bid_amounts))
    bid_std          = float(np.std(bid_amounts, ddof=1)) if num_bids > 1 else 0.0
    last_bid         = bid_amounts[-1]
    first_bid        = bid_amounts[0]
    auction_duration = bidtimes[-1] - bidtimes[0]
    openbid          = bids_sorted[0].openbid

    avg_bidderrate = float(np.mean(bidderrates)) if bidderrates else 0.0
    max_bidderrate = float(max(bidderrates))        if bidderrates else 0.0

    bid_range        = max_bid - min_bid
    bid_acceleration = last_bid - first_bid
    bids_per_hour    = (num_bids / auction_duration) if auction_duration > 0 else 0.0

    item_enc         = int(LE_ITEM.transform([bids_sorted[0].item])[0])
    auction_type_enc = int(LE_ATYPE.transform([bids_sorted[0].auction_type])[0])

    return {
        "num_bids":         num_bids,
        "max_bid":          max_bid,
        "min_bid":          min_bid,
        "mean_bid":         mean_bid,
        "bid_std":          bid_std,
        "last_bid":         last_bid,
        "first_bid":        first_bid,
        "avg_bidderrate":   avg_bidderrate,
        "max_bidderrate":   max_bidderrate,
        "auction_duration": auction_duration,
        "openbid":          openbid,
        "bid_range":        bid_range,
        "bid_acceleration": bid_acceleration,
        "bids_per_hour":    bids_per_hour,
        "item_enc":         item_enc,
        "auction_type_enc": auction_type_enc,
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", summary="Health check + API info")
def root():
    return {
        "status":              "ok",
        "message":             "Auction Price Prediction API is running.",
        "model":               type(model).__name__,
        "features":            feature_cols,
        "valid_items":         ITEM_CLASSES,
        "valid_auction_types": ATYPE_CLASSES,
    }


@app.get("/health", summary="Simple health check")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse,
          summary="Predict from raw bid records")
def predict(request: PredictionRequest):
    """
    Send all bid records for a single auction.
    The API aggregates them using the same logic as the training pipeline
    and returns the predicted final price in USD.
    """
    try:
        feat  = _aggregate_bids(request.bids)
        price = _predict_from_feature_dict(feat)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PredictionResponse(
        predicted_price   = round(price, 2),
        model_used        = type(model).__name__,
        num_bids_received = len(request.bids),
        features_used     = {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in feat.items()
        },
    )


@app.post("/predict/direct", summary="Predict from pre-aggregated features")
def predict_direct(request: DirectPredictRequest):
    """
    Supply the aggregated statistics directly — skips raw bid aggregation.
    Useful for external pipelines that already computed features.
    """
    try:
        feat = {
            "num_bids":         request.num_bids,
            "max_bid":          request.max_bid,
            "min_bid":          request.min_bid,
            "mean_bid":         request.mean_bid,
            "bid_std":          request.bid_std,
            "last_bid":         request.last_bid,
            "first_bid":        request.first_bid,
            "avg_bidderrate":   request.avg_bidderrate,
            "max_bidderrate":   request.max_bidderrate,
            "auction_duration": request.auction_duration,
            "openbid":          request.openbid,
            "bid_range":        request.bid_range,
            "bid_acceleration": request.bid_acceleration,
            "bids_per_hour":    request.bids_per_hour,
            "item_enc":         int(LE_ITEM.transform([request.item])[0]),
            "auction_type_enc": int(LE_ATYPE.transform([request.auction_type])[0]),
        }
        price = _predict_from_feature_dict(feat)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "predicted_price": round(price, 2),
        "model_used":      type(model).__name__,
    }


@app.get("/model/info", summary="Model metadata")
def model_info():
    return {
        "model_type":          type(model).__name__,
        "model_params":        model.get_params(),
        "feature_columns":     feature_cols,
        "valid_items":         ITEM_CLASSES,
        "valid_auction_types": ATYPE_CLASSES,
        "target":              "Predicted auction final price in USD (log1p inverse applied)",
    }