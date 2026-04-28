"""
vertex_deploy.py — Deploy SilentDisaster model to Vertex AI
Enables scalable, managed ML inference on Google Cloud.

Usage:
    python vertex_deploy.py --project your-project --upload
    python vertex_deploy.py --project your-project --deploy
    python vertex_deploy.py --project your-project --predict

Docs: https://cloud.google.com/vertex-ai/docs/predictions/deploy-model-api
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

# ── FEATURE CONFIG (must match train.py) ─────────────────────────────────────

FEATURE_COLS = [
    "ndvi_anomaly","lag_1","lag_2","lag_3","lag_4","lag_5","lag_6",
    "rolling_mean_3","rolling_mean_6","rolling_std_3",
    "month","season","trend_6m","acceleration","cumulative_stress","volatility_3m",
]

# ── PREDICTOR CLASS (for Vertex AI custom container) ─────────────────────────

class SilentDisasterPredictor:
    """
    Vertex AI-compatible predictor class.
    Loaded automatically when deployed as a custom container.
    """

    def __init__(self):
        self.model    = None
        self.features = None
        self.metadata = None

    def load(self, artifacts_uri: str):
        """Called by Vertex AI when deploying."""
        import joblib, json
        self.model    = joblib.load(f"{artifacts_uri}/silent_disaster_model.pkl")
        self.features = json.load(open(f"{artifacts_uri}/feature_names.json"))
        self.metadata = json.load(open(f"{artifacts_uri}/model_metadata.json"))
        print(f"✅ Model loaded: {self.metadata['model_type']}")

    def predict(self, instances: list) -> list:
        """
        Called for each prediction request.
        instances: list of dicts with keys matching FEATURE_COLS
        """
        results = []
        for inst in instances:
            anomaly = inst.get("current_anomaly", 0)
            history = inst.get("historical_anomalies", [anomaly]*6)

            while len(history) < 6:
                history.insert(0, anomaly)

            row = {
                "ndvi_anomaly":     anomaly,
                "lag_1": history[-1], "lag_2": history[-2],
                "lag_3": history[-3], "lag_4": history[-4],
                "lag_5": history[-5], "lag_6": history[-6],
                "rolling_mean_3":   float(np.mean(history[-3:])),
                "rolling_mean_6":   float(np.mean(history[-6:])),
                "rolling_std_3":    float(np.std(history[-3:])),
                "month":            inst.get("month", 6),
                "season":           inst.get("month", 6) % 4,
                "trend_6m":         history[-1] - history[-6],
                "acceleration":     (history[-1]-history[-2])-(history[-2]-history[-3]),
                "cumulative_stress": sum(1 for x in history[-6:] if x < -1),
                "volatility_3m":    float(np.std(history[-3:])),
            }

            X = pd.DataFrame([row])[self.features]
            risk  = float(self.model.predict_proba(X)[0][1])
            level = ("CRITICAL" if risk >= 0.8 else
                     "HIGH"     if risk >= 0.6 else
                     "MODERATE" if risk >= 0.3 else "LOW")

            results.append({
                "region":      inst.get("region", "Unknown"),
                "risk_score":  round(risk, 3),
                "alert_level": level,
                "lead_weeks":  8,
            })
        return results


# ── LOCAL TEST ────────────────────────────────────────────────────────────────

def test_local():
    """Test predictor locally before deploying."""
    predictor = SilentDisasterPredictor()
    predictor.model    = joblib.load("silent_disaster_model.pkl")
    predictor.features = json.load(open("feature_names.json"))
    predictor.metadata = json.load(open("model_metadata.json"))

    test_instances = [
        {"region":"Horn of Africa","current_anomaly":-1.8,
         "historical_anomalies":[-1.2,-1.4,-1.5,-1.6,-1.7,-1.8],"month":3},
        {"region":"Maharashtra","current_anomaly":-1.4,
         "historical_anomalies":[-0.9,-1.1,-1.2,-1.3,-1.4,-1.4],"month":5},
        {"region":"Amazon","current_anomaly":-0.8,
         "historical_anomalies":[-0.4,-0.5,-0.6,-0.7,-0.8,-0.8],"month":8},
    ]

    print("=== LOCAL VERTEX AI PREDICTION TEST ===\n")
    results = predictor.predict(test_instances)
    for r in results:
        emoji = {"CRITICAL":"🔴","HIGH":"🟠","MODERATE":"🟡","LOW":"🟢"}[r["alert_level"]]
        print(f"{emoji} {r['region']}: {r['risk_score']:.0%} — {r['alert_level']}")


# ── VERTEX AI UPLOAD & DEPLOY ─────────────────────────────────────────────────

def upload_to_vertex(project: str, region: str = "us-central1"):
    """Upload model artifacts to Vertex AI Model Registry."""
    from google.cloud import aiplatform
    aiplatform.init(project=project, location=region)

    # Upload model to GCS first
    bucket = f"{project}-silent-disaster"
    os.system(f"gsutil mb -p {project} gs://{bucket} 2>/dev/null || true")
    os.system(f"gsutil cp silent_disaster_model.pkl gs://{bucket}/model/")
    os.system(f"gsutil cp feature_names.json gs://{bucket}/model/")
    os.system(f"gsutil cp model_metadata.json gs://{bucket}/model/")

    print(f"✅ Artifacts uploaded to gs://{bucket}/model/")

    # Register model in Vertex AI
    model = aiplatform.Model.upload(
        display_name  = "silent-disaster-detector",
        artifact_uri  = f"gs://{bucket}/model/",
        serving_container_image_uri = "us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-4:latest",
        description   = "XGBoost model for slow-onset disaster early warning",
    )
    print(f"✅ Model registered: {model.resource_name}")
    return model


def deploy_endpoint(model, project: str, region: str = "us-central1"):
    """Deploy model to a Vertex AI endpoint for online predictions."""
    from google.cloud import aiplatform
    aiplatform.init(project=project, location=region)

    endpoint = model.deploy(
        machine_type       = "n1-standard-2",
        min_replica_count  = 1,
        max_replica_count  = 3,
        traffic_percentage = 100,
    )
    print(f"✅ Endpoint live: {endpoint.resource_name}")
    print(f"🔗 Predict URL: {endpoint._prediction_client._target}")
    return endpoint


def predict_vertex(endpoint_name: str, project: str, region: str = "us-central1"):
    """Send a test prediction to a deployed Vertex AI endpoint."""
    from google.cloud import aiplatform
    aiplatform.init(project=project, location=region)

    endpoint = aiplatform.Endpoint(endpoint_name)
    instance = {
        "current_anomaly":      -1.8,
        "historical_anomalies": [-1.2,-1.4,-1.5,-1.6,-1.7,-1.8],
        "region":               "Horn of Africa",
        "month":                3,
    }
    result = endpoint.predict(instances=[instance])
    print("Vertex AI prediction:", json.dumps(result.predictions, indent=2))


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project",  required=False, default="silent-disaster")
    parser.add_argument("--region",   default="us-central1")
    parser.add_argument("--test",     action="store_true", help="Test locally")
    parser.add_argument("--upload",   action="store_true", help="Upload to Vertex AI")
    parser.add_argument("--deploy",   action="store_true", help="Deploy endpoint")
    parser.add_argument("--predict",  help="Endpoint name for test prediction")
    args = parser.parse_args()

    if args.test or (not args.upload and not args.deploy and not args.predict):
        test_local()
    if args.upload:
        model = upload_to_vertex(args.project, args.region)
    if args.deploy:
        model = upload_to_vertex(args.project, args.region)
        deploy_endpoint(model, args.project, args.region)
    if args.predict:
        predict_vertex(args.predict, args.project, args.region)
