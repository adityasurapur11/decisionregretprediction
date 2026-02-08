# ======================================================
# Decision Regret Prediction - Real-Time Inference (v2)
# TECH DEPTH VERSION
# ======================================================

import joblib
import pandas as pd
import numpy as np

# 1. LOAD TRAINED MODEL
print("Loading Research-Grade Model (v2)...")
model = joblib.load("regret_prediction_model_v2.pkl")

# 2. FEATURE CALCULATION LOGIC
def calculate_advanced_features(t, s, r_scroll, r_past):
    # Confidence Score
    initial_confidence = 0.9
    effective_lambda = 0.0001 * (1 + r_past)
    time_decay = np.exp(-effective_lambda * t)
    switch_penalty = 0.04 * (s ** 1.2)
    conf = max(0.05, (initial_confidence * time_decay) - switch_penalty)
    
    # Confusion Index
    confusion = (s / 10) * (1 - r_scroll / 100)
    
    # Hesitation Ratio (placeholder hover time = 15s)
    hesitation = 15 / (t + 1)
    
    # Regret Type Logic (Estimated)
    regret_type = 2 if conf < 0.3 else (1 if confusion > 0.6 else 0)
    
    return conf, confusion, hesitation, regret_type

# 3. SAMPLE INPUT (Scenario: High Confusion)
t_val, s_val, r_scroll_val, r_past_val = 1400, 8, 20, 0.4
conf, conf_idx, hes_ratio, reg_type = calculate_advanced_features(t_val, s_val, r_scroll_val, r_past_val)

new_decision = {
    "decision_time_sec": t_val,
    "course_switch_count": s_val,
    "review_scroll_percent": r_scroll_val,
    "hover_time_sec": 15,
    "past_regret_rate": r_past_val,
    "time_of_day": 2,
    "confidence_score": conf,
    "confusion_index": conf_idx,
    "hesitation_ratio": hes_ratio,
    "regret_type": reg_type
}

# 4. PREDICT
input_df = pd.DataFrame([new_decision])
prob = model.predict_proba(input_df)[0][1]

# 5. RESULTS
print("\n--- TECH DEPTH INFERENCE ---")
print(f"Confidence: {round(conf, 4)} | Confusion Index: {round(conf_idx, 4)}")
print(f"Predicted Regret Probability: {round(prob * 100, 2)}%")

if prob < 0.35:
    status = "OPTIMAL"
elif prob < 0.7:
    status = "REINFORCE CONFIDENCE"
else:
    status = "PREVENTIVE INTERVENTION"

print(f"STATUS: {status}")
