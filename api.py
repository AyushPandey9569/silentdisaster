"""
api.py — SilentDisaster Detector  |  FastAPI Production Backend
Combines Version-1 API structure + Version-2 ML + Gemini integration
"""

import json
import os
from datetime import datetime
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="Silent Disaster Detector API",
    description="Early warning system for slow-onset disasters using satellite data + AI",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ─── LOAD MODEL ────────────────────────────────────────────────────────────────

try:
    model    = joblib.load("silent_disaster_model.pkl")
    features = json.load(open("feature_names.json"))
    metadata = json.load(open("model_metadata.json"))
    MODEL_LOADED = True
    print(f"✅ Model loaded: {metadata.get('model_type','?')}  "
          f"F1={metadata['performance']['f1_score']}  "
          f"AUC={metadata['performance']['roc_auc']}")
except Exception as e:
    model = features = metadata = None
    MODEL_LOADED = False
    print(f"⚠️  Running in demo mode: {e}")

# ─── IN-MEMORY STORE (replace with Firestore/SQLite in production) ─────────────

alert_history:    list = []
monitoring_store: dict = {}

# ─── SCHEMAS ───────────────────────────────────────────────────────────────────

class RiskRequest(BaseModel):
    region:               str
    current_anomaly:      float
    historical_anomalies: List[float]
    latitude:             Optional[float] = None
    longitude:            Optional[float] = None

class RiskResponse(BaseModel):
    region:             str
    risk_score:         float
    alert_level:        str
    recommended_action: str
    timestamp:          str
    lead_time_weeks:    int
    model_type:         str
    confidence_pct:     float

class AlertWebhook(BaseModel):
    url:     str
    regions: List[str]

# ─── HELPERS ───────────────────────────────────────────────────────────────────

def build_features(anomaly: float, history: List[float]) -> pd.DataFrame:
    while len(history) < 6:
        history.insert(0, anomaly)
    row = {
        "ndvi_anomaly":    anomaly,
        "lag_1":           history[-1],
        "lag_2":           history[-2],
        "lag_3":           history[-3],
        "lag_4":           history[-4],
        "lag_5":           history[-5],
        "lag_6":           history[-6],
        "rolling_mean_3":  float(np.mean(history[-3:])),
        "rolling_mean_6":  float(np.mean(history[-6:])),
        "rolling_std_3":   float(np.std(history[-3:])),
        "month":           datetime.now().month,
        "season":          datetime.now().month % 4,
        "trend_6m":        history[-1] - history[-6],
        "acceleration":    (history[-1]-history[-2]) - (history[-2]-history[-3]),
        "cumulative_stress": sum(1 for x in history[-6:] if x < -1),
        "volatility_3m":   float(np.std(history[-3:])),
    }
    return pd.DataFrame([row])[features]


def calculate_risk(anomaly: float, history: List[float]) -> float:
    if not MODEL_LOADED:
        # Demo fallback — deterministic thresholds
        if anomaly < -2.0: return 0.92
        if anomaly < -1.5: return 0.75
        if anomaly < -1.0: return 0.48
        if anomaly < -0.5: return 0.28
        return 0.10
    return float(model.predict_proba(build_features(anomaly, history.copy()))[0][1])


def alert_level_from_risk(risk: float):
    if risk >= 0.8: return "🔴 CRITICAL", "IMMEDIATE ACTION REQUIRED"
    if risk >= 0.6: return "🟠 HIGH",     "PREPARE FOR INTERVENTION"
    if risk >= 0.3: return "🟡 MODERATE", "INCREASE MONITORING FREQUENCY"
    return "🟢 LOW", "CONTINUE ROUTINE MONITORING"


def gemini_explain(region: str, risk: float, anomaly: float) -> str:
    """
    Optional Gemini explanation — enabled when GEMINI_API_KEY env var is set.
    Falls back to a template if Gemini is not configured.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        severity = "severe" if risk >= 0.8 else "significant" if risk >= 0.6 else "moderate"
        return (
            f"Satellite data shows {severity} vegetation stress in {region} "
            f"(NDVI anomaly: {anomaly:.2f}). "
            f"Risk score of {risk:.0%} indicates early-stage drought formation. "
            f"Immediate field verification and pre-positioning of humanitarian resources is recommended."
        )
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        m = genai.GenerativeModel("gemini-pro")
        prompt = (
            f"You are a disaster response expert. "
            f"Region: {region}, NDVI anomaly: {anomaly:.2f}, Risk: {risk:.0%}. "
            f"Write 2 concise sentences: (1) what this means for local communities, "
            f"(2) the single most important action to take right now."
        )
        return m.generate_content(prompt).text.strip()
    except Exception as e:
        return f"[Gemini unavailable: {e}]"


async def _trigger_alert(region: str, risk: float, data: dict):
    level, action = alert_level_from_risk(risk)
    explanation   = gemini_explain(region, risk, data.get("current_anomaly", 0))
    alert = {
        "region":      region,
        "risk_score":  risk,
        "alert_level": level,
        "action":      action,
        "explanation": explanation,
        "timestamp":   datetime.utcnow().isoformat() + "Z",
        "data":        data,
    }
    alert_history.append(alert)

    # Webhook dispatch (add real HTTP calls here in production)
    try:
        wh = json.load(open("webhooks.json"))
        for hook in wh:
            if region in hook.get("regions", []):
                # requests.post(hook["url"], json=alert)  # uncomment in production
                pass
    except FileNotFoundError:
        pass

# ─── ENDPOINTS ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name":         "Silent Disaster Detector API",
        "version":      "2.0.0",
        "model_loaded": MODEL_LOADED,
        "model_type":   metadata.get("model_type") if metadata else "demo",
        "performance":  metadata.get("performance") if metadata else {},
        "timestamp":    datetime.utcnow().isoformat() + "Z",
    }


@app.get("/health")
async def health():
    return {
        "status":             "healthy",
        "model_status":       "loaded" if MODEL_LOADED else "demo_mode",
        "monitoring_regions": len(monitoring_store),
        "alerts_generated":   len(alert_history),
    }


@app.post("/predict", response_model=RiskResponse)
async def predict(req: RiskRequest):
    """Core endpoint — predict disaster risk 6-8 weeks ahead."""
    try:
        risk  = calculate_risk(req.current_anomaly, req.historical_anomalies)
        level, action = alert_level_from_risk(risk)
        return RiskResponse(
            region             = req.region,
            risk_score         = round(risk, 3),
            alert_level        = level,
            recommended_action = action,
            timestamp          = datetime.utcnow().isoformat() + "Z",
            lead_time_weeks    = 8,
            model_type         = metadata.get("model_type","demo") if metadata else "demo",
            confidence_pct     = round(risk * 100, 1),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain")
async def explain(req: RiskRequest):
    """Returns Gemini-generated plain-language explanation for the alert."""
    risk = calculate_risk(req.current_anomaly, req.historical_anomalies)
    text = gemini_explain(req.region, risk, req.current_anomaly)
    return {"region": req.region, "risk_score": round(risk, 3), "explanation": text}


@app.post("/monitor")
async def monitor(req: RiskRequest, bg: BackgroundTasks):
    """Register a region for monitoring; auto-triggers alerts at risk ≥ 0.6."""
    rid  = f"{req.region}_{datetime.utcnow().timestamp()}"
    data = req.model_dump()
    monitoring_store[rid] = {**data, "started_at": datetime.utcnow().isoformat()}

    risk = calculate_risk(req.current_anomaly, req.historical_anomalies)
    if risk >= 0.6:
        bg.add_task(_trigger_alert, req.region, risk, data)

    return {"status": "monitoring_started", "region_id": rid,
            "initial_risk": round(risk, 3), "alert_triggered": risk >= 0.6}


@app.get("/alerts")
async def get_alerts(limit: int = 20):
    return {"total": len(alert_history), "alerts": alert_history[-limit:]}


@app.get("/regions")
async def get_regions():
    return {"count": len(monitoring_store), "regions": list(monitoring_store.values())}


@app.get("/backtest")
async def get_backtest():
    """Returns historical backtest validation results."""
    if metadata and "backtest" in metadata:
        return {"results": metadata["backtest"],
                "summary": f"{sum(r['detected'] for r in metadata['backtest'])}/{len(metadata['backtest'])} disasters detected"}
    return {"results": [], "summary": "No backtest data available"}


@app.post("/webhook")
async def register_webhook(wh: AlertWebhook):
    hooks = []
    try:
        hooks = json.load(open("webhooks.json"))
    except FileNotFoundError:
        pass
    hooks.append(wh.model_dump())
    json.dump(hooks, open("webhooks.json", "w"))
    return {"status": "registered", "url": wh.url, "regions": wh.regions}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, reload=True)
