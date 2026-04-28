"""
api.py - SilentDisaster Detector FastAPI backend.

Provides the ML prediction API plus optional Google Earth Engine tile endpoints
for the dashboard. Earth Engine falls back cleanly when credentials are absent.
"""

import json
import os
from datetime import datetime
from typing import List, Optional

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    import joblib
    import numpy as np
    import pandas as pd
except Exception:
    joblib = np = pd = None

app = FastAPI(
    title="Silent Disaster Detector API",
    description="Early warning system for slow-onset disasters using satellite data + AI",
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    if not all([joblib, np, pd]):
        raise RuntimeError("ML dependencies are not installed")
    model = joblib.load("silent_disaster_model.pkl")
    features = json.load(open("feature_names.json"))
    metadata = json.load(open("model_metadata.json"))
    MODEL_LOADED = True
except Exception as exc:
    model = features = metadata = None
    MODEL_LOADED = False
    print(f"Running in demo mode: {exc}")

EE_AVAILABLE = False


def init_earth_engine():
    """Initialize Earth Engine when local service-account credentials exist."""
    global EE_AVAILABLE
    try:
        import ee

        creds_path = os.path.join(os.path.dirname(__file__), "gee_creds.json")
        project = os.environ.get("EARTHENGINE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")

        if os.path.exists(creds_path):
            with open(creds_path) as f:
                creds = json.load(f)
            service_account = creds.get("client_email")
            if not service_account:
                raise RuntimeError("gee_creds.json is missing client_email")
            project = project or creds.get("project_id")
            credentials = ee.ServiceAccountCredentials(service_account, creds_path)
            ee.Initialize(credentials, project=project)
        else:
            if not project:
                raise RuntimeError("set EARTHENGINE_PROJECT or provide gee_creds.json")
            ee.Initialize(project=project)

        EE_AVAILABLE = True
        print("Earth Engine initialized")
    except Exception as exc:
        EE_AVAILABLE = False
        print(f"Earth Engine unavailable: {exc}")


init_earth_engine()

alert_history: list = []
monitoring_store: dict = {}


class RiskRequest(BaseModel):
    region: str
    current_anomaly: float
    historical_anomalies: List[float]
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class RiskResponse(BaseModel):
    region: str
    risk_score: float
    alert_level: str
    recommended_action: str
    timestamp: str
    lead_time_weeks: int
    model_type: str
    confidence_pct: float


class AlertWebhook(BaseModel):
    url: str
    regions: List[str]


def build_features(anomaly: float, history: List[float]) -> pd.DataFrame:
    while len(history) < 6:
        history.insert(0, anomaly)
    row = {
        "ndvi_anomaly": anomaly,
        "lag_1": history[-1],
        "lag_2": history[-2],
        "lag_3": history[-3],
        "lag_4": history[-4],
        "lag_5": history[-5],
        "lag_6": history[-6],
        "rolling_mean_3": float(np.mean(history[-3:])),
        "rolling_mean_6": float(np.mean(history[-6:])),
        "rolling_std_3": float(np.std(history[-3:])),
        "month": datetime.now().month,
        "season": datetime.now().month % 4,
        "trend_6m": history[-1] - history[-6],
        "acceleration": (history[-1] - history[-2]) - (history[-2] - history[-3]),
        "cumulative_stress": sum(1 for x in history[-6:] if x < -1),
        "volatility_3m": float(np.std(history[-3:])),
    }
    return pd.DataFrame([row])[features]


def calculate_risk(anomaly: float, history: List[float]) -> float:
    if not MODEL_LOADED:
        if anomaly < -2.0:
            return 0.92
        if anomaly < -1.5:
            return 0.75
        if anomaly < -1.0:
            return 0.48
        if anomaly < -0.5:
            return 0.28
        return 0.10
    return float(model.predict_proba(build_features(anomaly, history.copy()))[0][1])


def alert_level_from_risk(risk: float):
    if risk >= 0.8:
        return "CRITICAL", "IMMEDIATE ACTION REQUIRED"
    if risk >= 0.6:
        return "HIGH", "PREPARE FOR INTERVENTION"
    if risk >= 0.3:
        return "MODERATE", "INCREASE MONITORING FREQUENCY"
    return "LOW", "CONTINUE ROUTINE MONITORING"


def gemini_explain(region: str, risk: float, anomaly: float) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        severity = "severe" if risk >= 0.8 else "significant" if risk >= 0.6 else "moderate"
        return (
            f"Satellite data shows {severity} vegetation stress in {region} "
            f"(NDVI anomaly: {anomaly:.2f}). Risk score of {risk:.0%} indicates "
            "early-stage drought formation. Field verification and resource "
            "pre-positioning are recommended."
        )
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model_client = genai.GenerativeModel("gemini-pro")
        prompt = (
            "You are a disaster response expert. "
            f"Region: {region}, NDVI anomaly: {anomaly:.2f}, Risk: {risk:.0%}. "
            "Write 2 concise sentences: what this means and the most important action."
        )
        return model_client.generate_content(prompt).text.strip()
    except Exception as exc:
        return f"[Gemini unavailable: {exc}]"


def earth_engine_tile(collection: str, band: str, year: int, vis: dict, layer: str):
    if not EE_AVAILABLE:
        raise HTTPException(503, detail="Earth Engine not available")
    if year < 2010 or year > 2024:
        raise HTTPException(400, detail=f"Year {year} out of range (2010-2024)")

    try:
        import ee

        image = (
            ee.ImageCollection(collection)
            .filterDate(f"{year}-01-01", f"{year}-12-31")
            .select(band)
            .mean()
            .visualize(**vis)
        )
        map_id = image.getMapId()
        tile_fetcher = map_id.get("tile_fetcher")
        tile_url = getattr(tile_fetcher, "url_format", None)
        if not tile_url:
            token = map_id.get("token", "")
            token_suffix = f"?token={token}" if token else ""
            tile_url = (
                f"https://earthengine.googleapis.com/map/{map_id['mapid']}"
                f"/{{z}}/{{x}}/{{y}}{token_suffix}"
            )
        return {
            "url": tile_url,
            "mapid": map_id["mapid"],
            "token": map_id.get("token", ""),
            "year": year,
            "layer": layer,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, detail=f"Failed to generate tile: {exc}")


async def _trigger_alert(region: str, risk: float, data: dict):
    level, action = alert_level_from_risk(risk)
    alert_history.append(
        {
            "region": region,
            "risk_score": risk,
            "alert_level": level,
            "action": action,
            "explanation": gemini_explain(region, risk, data.get("current_anomaly", 0)),
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "data": data,
        }
    )


@app.get("/")
async def root():
    return {
        "name": "Silent Disaster Detector API",
        "version": "4.0.0",
        "model_loaded": MODEL_LOADED,
        "ee_available": EE_AVAILABLE,
        "model_type": metadata.get("model_type") if metadata else "demo",
        "performance": metadata.get("performance") if metadata else {},
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_status": "loaded" if MODEL_LOADED else "demo_mode",
        "ee_available": EE_AVAILABLE,
        "monitoring_regions": len(monitoring_store),
        "alerts_generated": len(alert_history),
    }


@app.post("/predict", response_model=RiskResponse)
async def predict(req: RiskRequest):
    try:
        risk = calculate_risk(req.current_anomaly, req.historical_anomalies)
        level, action = alert_level_from_risk(risk)
        return RiskResponse(
            region=req.region,
            risk_score=round(risk, 3),
            alert_level=level,
            recommended_action=action,
            timestamp=datetime.utcnow().isoformat() + "Z",
            lead_time_weeks=8,
            model_type=metadata.get("model_type", "demo") if metadata else "demo",
            confidence_pct=round(risk * 100, 1),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/explain")
async def explain(req: RiskRequest):
    risk = calculate_risk(req.current_anomaly, req.historical_anomalies)
    return {
        "region": req.region,
        "risk_score": round(risk, 3),
        "explanation": gemini_explain(req.region, risk, req.current_anomaly),
    }


@app.post("/monitor")
async def monitor(req: RiskRequest, bg: BackgroundTasks):
    region_id = f"{req.region}_{datetime.utcnow().timestamp()}"
    data = req.model_dump()
    monitoring_store[region_id] = {**data, "started_at": datetime.utcnow().isoformat()}
    risk = calculate_risk(req.current_anomaly, req.historical_anomalies)
    if risk >= 0.6:
        bg.add_task(_trigger_alert, req.region, risk, data)
    return {
        "status": "monitoring_started",
        "region_id": region_id,
        "initial_risk": round(risk, 3),
        "alert_triggered": risk >= 0.6,
    }


@app.get("/alerts")
async def get_alerts(limit: int = 20):
    return {"total": len(alert_history), "alerts": alert_history[-limit:]}


@app.get("/regions")
async def get_regions():
    return {"count": len(monitoring_store), "regions": list(monitoring_store.values())}


@app.get("/backtest")
async def get_backtest():
    if metadata and "backtest" in metadata:
        detected = sum(result["detected"] for result in metadata["backtest"])
        total = len(metadata["backtest"])
        return {"results": metadata["backtest"], "summary": f"{detected}/{total} disasters detected"}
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


@app.get("/gee/ndvi/{year}")
async def get_ndvi_tile_url(year: int):
    return earth_engine_tile(
        "MODIS/061/MOD13Q1",
        "NDVI",
        year,
        {"min": 0, "max": 7000, "palette": ["white", "green", "darkgreen"]},
        "NDVI",
    )


@app.get("/gee/lst/{year}")
async def get_lst_tile_url(year: int):
    return earth_engine_tile(
        "MODIS/061/MOD11A1",
        "LST_Day_1km",
        year,
        {"min": 13000, "max": 16000, "palette": ["blue", "yellow", "red"]},
        "LST",
    )


@app.get("/gee/evi/{year}")
async def get_evi_tile_url(year: int):
    return earth_engine_tile(
        "MODIS/061/MOD13Q1",
        "EVI",
        year,
        {"min": 0, "max": 5000, "palette": ["white", "yellow", "darkgreen"]},
        "EVI",
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, reload=True)
