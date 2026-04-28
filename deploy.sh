#!/bin/bash
# deploy.sh — Deploy SilentDisaster to Google Cloud Run
set -e

PROJECT_ID=$(gcloud config get-value project)
SERVICE="silent-disaster-detector"
REGION="us-central1"
IMAGE="gcr.io/$PROJECT_ID/$SERVICE"

echo "🚀 Deploying SilentDisaster Detector..."
echo "   Project : $PROJECT_ID"
echo "   Region  : $REGION"

# Build & push
echo "📦 Building container..."
gcloud builds submit --tag "$IMAGE"

# Deploy
echo "🌍 Deploying to Cloud Run..."
gcloud run deploy "$SERVICE" \
    --image "$IMAGE" \
    --platform managed \
    --region "$REGION" \
    --allow-unauthenticated \
    --memory 1Gi \
    --cpu 1 \
    --set-env-vars GEMINI_API_KEY="${GEMINI_API_KEY:-}"

URL=$(gcloud run services describe "$SERVICE" \
        --region "$REGION" --format "value(status.url)")

echo ""
echo "✅ Deployment complete!"
echo "🔗 Live URL: $URL"
echo "📊 Test:     curl $URL/health"
echo "🛰️  Predict:  curl -X POST $URL/predict -H 'Content-Type: application/json' \\"
echo "              -d '{\"region\":\"Horn of Africa\",\"current_anomaly\":-1.8,\"historical_anomalies\":[-1.2,-1.4,-1.5,-1.6,-1.7,-1.8]}'"
