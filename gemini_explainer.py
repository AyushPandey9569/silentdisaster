"""
gemini_explainer.py — Gemini-Powered Disaster Alert Engine
SilentDisaster Detector

Setup:
    pip install google-generativeai
    export GEMINI_API_KEY=your_key_here
    python gemini_explainer.py

Get free API key: https://makersuite.google.com/app/apikey
"""

import json
import os
from datetime import datetime
from typing import Optional

# ── TEMPLATE FALLBACK (works without API key) ─────────────────────────────────

TEMPLATES = {
    "CRITICAL": (
        "🔴 CRITICAL ALERT — {region}\n\n"
        "Satellite data shows SEVERE vegetation collapse (NDVI anomaly: {anomaly:.2f}). "
        "This pattern, sustained over {weeks} weeks, matches pre-famine signatures "
        "observed in the Horn of Africa 2022 and Sahel 2012 crises. "
        "Without intervention within 2–3 weeks, humanitarian conditions will deteriorate rapidly.\n\n"
        "IMMEDIATE ACTIONS REQUIRED:\n"
        "1. Deploy rapid assessment team to {region}\n"
        "2. Pre-position food aid (minimum 30-day supply for estimated {population})\n"
        "3. Activate emergency water distribution\n"
        "4. Alert UN OCHA and WFP country offices\n"
        "5. Issue Level-3 emergency declaration"
    ),
    "HIGH": (
        "🟠 HIGH ALERT — {region}\n\n"
        "Sustained below-threshold NDVI readings ({anomaly:.2f}) over {weeks} weeks "
        "indicate developing drought stress. Trend is accelerating. "
        "Risk score {risk:.0%} — intervention now is 3–5x more cost-effective than post-declaration response.\n\n"
        "RECOMMENDED ACTIONS:\n"
        "1. Conduct field verification assessment\n"
        "2. Pre-position logistics and supply chains\n"
        "3. Alert humanitarian partners\n"
        "4. Activate early response protocols"
    ),
    "MODERATE": (
        "🟡 MODERATE WATCH — {region}\n\n"
        "Vegetation stress building (NDVI: {anomaly:.2f}). "
        "Pattern consistent with early-stage drought formation. "
        "Continue close monitoring — weekly satellite updates recommended.\n\n"
        "ACTIONS:\n"
        "1. Increase monitoring to weekly\n"
        "2. Brief local government partners\n"
        "3. Review contingency plans"
    ),
}

POPULATION_ESTIMATES = {
    "Horn of Africa": "2.1 million people",
    "Maharashtra": "1.4 million people",
    "Amazon Basin": "800,000 people",
    "Sahel": "3.2 million people",
    "East Africa": "1.8 million people",
}


# ── GEMINI CLASS ──────────────────────────────────────────────────────────────

class GeminiDisasterExplainer:
    """
    Generates human-readable disaster alerts using Gemini.
    Falls back to templates if API key not set.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.model   = None

        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel("gemini-1.5-flash")
                print("✅ Gemini initialized (gemini-1.5-flash)")
            except Exception as e:
                print(f"⚠️  Gemini init failed: {e} — using templates")
        else:
            print("⚠️  No GEMINI_API_KEY — using template mode")
            print("    Get free key: https://makersuite.google.com/app/apikey")

    def _alert_level(self, risk: float) -> str:
        if risk >= 0.8: return "CRITICAL"
        if risk >= 0.6: return "HIGH"
        if risk >= 0.3: return "MODERATE"
        return "LOW"

    def _template_alert(self, region: str, risk: float, anomaly: float,
                         weeks_stressed: int = 6) -> str:
        level = self._alert_level(risk)
        tmpl  = TEMPLATES.get(level, TEMPLATES["MODERATE"])
        return tmpl.format(
            region     = region,
            risk       = risk,
            anomaly    = anomaly,
            weeks      = weeks_stressed,
            population = POPULATION_ESTIMATES.get(region, "affected population"),
        )

    def generate_alert(self, region: str, risk: float, anomaly: float,
                        historical: list = None, lead_weeks: int = 8) -> dict:
        """
        Generate a full disaster alert with Gemini explanation.

        Returns dict with keys: level, risk_score, short_summary,
                                full_explanation, recommended_actions, timestamp
        """
        level = self._alert_level(risk)
        weeks = sum(1 for v in (historical or []) if v < -1.0)

        # ── Gemini explanation ──
        if self.model:
            prompt = f"""You are a senior disaster response analyst at the UN.

Satellite data alert:
- Region: {region}
- NDVI Anomaly: {anomaly:.2f} (scale: normal=0, severe drought=-2.5)
- Risk Score: {risk:.0%} (model confidence)
- Alert Level: {level}
- Weeks below stress threshold: {weeks}
- Lead time before potential declaration: {lead_weeks} weeks

Write a concise professional alert (3-4 sentences) covering:
1. What the satellite data shows physically
2. What this means for local communities RIGHT NOW
3. The single most critical action to take in the next 72 hours

Be direct. No hedging. Use specific numbers."""

            try:
                response = self.model.generate_content(prompt)
                explanation = response.text.strip()
            except Exception as e:
                explanation = self._template_alert(region, risk, anomaly, weeks)
        else:
            explanation = self._template_alert(region, risk, anomaly, weeks)

        # ── Action recommendations ──
        if level == "CRITICAL":
            actions = [
                "Deploy rapid assessment team within 48 hours",
                "Pre-position 30-day food/water supply",
                "Activate emergency communication channels",
                "Alert UN OCHA, WFP, and UNICEF country offices",
                "Issue Level-3 humanitarian emergency declaration",
            ]
        elif level == "HIGH":
            actions = [
                "Conduct field verification within 1 week",
                "Pre-position logistics and supply chains",
                "Brief local government and NGO partners",
                "Activate early response protocols",
            ]
        else:
            actions = [
                "Increase satellite monitoring to weekly",
                "Brief local government partners",
                "Review and update contingency plans",
            ]

        return {
            "region":              region,
            "level":               level,
            "risk_score":          round(risk, 3),
            "ndvi_anomaly":        round(anomaly, 2),
            "lead_weeks":          lead_weeks,
            "explanation":         explanation,
            "recommended_actions": actions,
            "timestamp":           datetime.utcnow().isoformat() + "Z",
            "powered_by":          "Gemini 1.5 Flash" if self.model else "Template",
        }

    def generate_situation_report(self, regions_data: list) -> str:
        """Generate a full multi-region situation report."""
        critical = [r for r in regions_data if r["level"] == "CRITICAL"]
        high     = [r for r in regions_data if r["level"] == "HIGH"]

        header = (
            f"\n{'='*64}\n"
            f"  SILENT DISASTER DETECTOR — SITUATION REPORT\n"
            f"  {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}\n"
            f"{'='*64}\n\n"
            f"SUMMARY\n{'-'*40}\n"
            f"Critical regions : {len(critical)}\n"
            f"High-risk regions: {len(high)}\n"
            f"Total monitored  : {len(regions_data)}\n\n"
        )

        body = "REGION DETAILS\n" + "-"*40 + "\n"
        for r in sorted(regions_data, key=lambda x: -x["risk_score"]):
            body += (
                f"\n📍 {r['region']}\n"
                f"   Level     : {r['level']}\n"
                f"   Risk      : {r['risk_score']:.0%}\n"
                f"   NDVI      : {r['ndvi_anomaly']:.2f}\n"
                f"   Lead time : {r['lead_weeks']} weeks\n"
                f"   Analysis  : {r['explanation'][:200]}...\n"
                f"   Action #1 : {r['recommended_actions'][0]}\n"
            )

        footer = (
            f"\n{'='*64}\n"
            f"Generated by SilentDisaster AI · "
            f"Powered by Google Earth Engine + Gemini\n"
            f"{'='*64}\n"
        )
        return header + body + footer


# ── DEMO ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    explainer = GeminiDisasterExplainer()

    test_cases = [
        {"region": "Horn of Africa",  "risk": 0.76, "anomaly": -1.8,
         "historical": [-1.2,-1.4,-1.5,-1.6,-1.7,-1.8]},
        {"region": "Maharashtra",     "risk": 0.58, "anomaly": -1.4,
         "historical": [-0.9,-1.1,-1.2,-1.3,-1.4,-1.4]},
        {"region": "Amazon Basin",    "risk": 0.34, "anomaly": -0.8,
         "historical": [-0.4,-0.5,-0.6,-0.7,-0.8,-0.8]},
    ]

    all_alerts = []
    for tc in test_cases:
        alert = explainer.generate_alert(**tc)
        all_alerts.append(alert)
        print(f"\n{'='*50}")
        print(f"Region  : {alert['region']}")
        print(f"Level   : {alert['level']}  ({alert['risk_score']:.0%})")
        print(f"Powered : {alert['powered_by']}")
        print(f"\nExplanation:\n{alert['explanation']}")
        print(f"\nTop action: {alert['recommended_actions'][0]}")

    print(explainer.generate_situation_report(all_alerts))

    # Save sample output
    with open("sample_alerts.json", "w") as f:
        json.dump(all_alerts, f, indent=2)
    print("\n✅ Alerts saved to sample_alerts.json")
