from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI(title="Decision Regret AI Engine")

# Load the research-grade model
MODEL_PATH = "regret_prediction_model_v2.pkl"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model file {MODEL_PATH} not found. Please run train_model.py first.")

model = joblib.load(MODEL_PATH)

class DecisionInput(BaseModel):
    decision_time_sec: int
    course_switch_count: int
    review_scroll_percent: int
    hover_time_sec: int
    past_regret_rate: float
    time_of_day: int

def calculate_advanced_features(d: DecisionInput):
    # Confidence Score Logic
    initial_confidence = 0.9
    effective_lambda = 0.0001 * (1 + d.past_regret_rate)
    time_decay = np.exp(-effective_lambda * d.decision_time_sec)
    switch_penalty = 0.04 * (d.course_switch_count ** 1.2)
    conf = max(0.05, (initial_confidence * time_decay) - switch_penalty)
    
    # Confusion Index
    confusion = (d.course_switch_count / 10) * (1 - d.review_scroll_percent / 100)
    
    # Hesitation Ratio
    hesitation = d.hover_time_sec / (d.decision_time_sec + 1)
    
    # Regret Type Logic
    regret_type = 2 if conf < 0.3 else (1 if confusion > 0.6 else 0)
    
    return {
        "confidence_score": conf,
        "confusion_index": confusion,
        "hesitation_ratio": hesitation,
        "regret_type": regret_type
    }

@app.post("/predict")
async def predict_regret(data: DecisionInput):
    # 1. Feature Engineering
    adv = calculate_advanced_features(data)
    
    # 2. Prepare Input for Model
    input_dict = data.dict()
    input_dict.update(adv)
    input_df = pd.DataFrame([input_dict])
    
    # 3. Inference
    prob = model.predict_proba(input_df)[0][1]
    
    # 4. Intervention Strategy
    if prob < 0.35:
        level = "LOW"
        color = "success"
        msg = "Optimal decision path detected. User is confident."
        action = "Allow seamless enrollment."
    elif prob < 0.7:
        level = "MEDIUM"
        color = "warning"
        msg = "Moderate hesitation detected. User might need reassurance."
        action = "Display social proof and top review highlights."
    else:
        level = "HIGH"
        color = "danger"
        msg = "High regret risk! Significant cognitive friction detected."
        action = "Trigger 'Decision Pause' and suggest side-by-side comparison."

    return {
        "probability": round(prob * 100, 2),
        "level": level,
        "color": color,
        "message": msg,
        "action": action,
        "features": {
            "confidence": round(adv["confidence_score"], 3),
            "confusion": round(adv["confusion_index"], 3)
        }
    }

# Serve Frontend
@app.get("/")
async def read_index():
    return FileResponse('index.html')

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
