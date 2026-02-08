# ======================================================
# Decision Regret Dataset Generator - TECH DEPTH VERSION
# ======================================================

import random
import pandas as pd
import numpy as np

# ----------------------------------
# CONFIGURATION
# ----------------------------------
NUM_SAMPLES = 100_000
np.random.seed(42)
random.seed(42)

def generate_tech_depth_data():
    data = []
    for _ in range(NUM_SAMPLES):
        # Base Features
        decision_time_sec = random.randint(20, 1800)
        course_switch_count = random.randint(0, 10)
        review_scroll_percent = random.randint(0, 100)
        hover_time_sec = random.randint(1, 30)
        past_regret_rate = round(random.uniform(0, 1), 2)
        time_of_day = random.choice([0, 1, 2])  # 0=Morning, 1=Afternoon, 2=Night
        
        # 1. ADVANCED CONFIDENCE DECAY (Non-linear)
        # Confidence = C0 * e^(-lambda * t) * (1 - p * s)
        # where lambda is higher for users with high past_regret_rate
        initial_confidence = random.uniform(0.8, 1.0)
        base_lambda = 0.0001
        user_sensitivity = 1 + past_regret_rate
        effective_lambda = base_lambda * user_sensitivity
        
        time_decay = np.exp(-effective_lambda * decision_time_sec)
        switch_penalty = 0.04 * (course_switch_count ** 1.2) # Power law penalty
        confidence_score = max(0.05, (initial_confidence * time_decay) - switch_penalty)

        # 2. INTERACTION FEATURES (Tech Depth)
        # Confusion Index: High switches + low scroll (skimming due to frustration)
        confusion_index = (course_switch_count / 10) * (1 - review_scroll_percent / 100)
        
        # Hesitation Ratio: Hover time relative to decision time
        hesitation_ratio = hover_time_sec / (decision_time_sec + 1)

        # 3. REGRET TYPES (Categorical encoding)
        # 0: None, 1: Process, 2: Outcome
        if confidence_score < 0.3:
            regret_type = 2 # Outcome Regret
        elif confusion_index > 0.6:
            regret_type = 1 # Process Regret
        else:
            regret_type = 0

        # 4. REFINED SCORING LOGIC
        # Non-linear weighting
        logit = (
            2.5 * (1 - confidence_score) + 
            1.8 * confusion_index + 
            1.2 * past_regret_rate + 
            0.8 * hesitation_ratio +
            (0.5 if time_of_day == 2 else -0.2) -
            3.0 # Bias to balance classes
        )
        
        # Sigmoid for probability
        prob = 1 / (1 + np.exp(-logit))
        regret = 1 if prob > 0.5 else 0

        data.append([
            decision_time_sec,
            course_switch_count,
            review_scroll_percent,
            hover_time_sec,
            past_regret_rate,
            time_of_day,
            round(confidence_score, 4),
            round(confusion_index, 4),
            round(hesitation_ratio, 4),
            regret_type,
            regret
        ])

    columns = [
        "decision_time_sec", "course_switch_count", "review_scroll_percent",
        "hover_time_sec", "past_regret_rate", "time_of_day",
        "confidence_score", "confusion_index", "hesitation_ratio",
        "regret_type", "regret"
    ]
    return pd.DataFrame(data, columns=columns)

# Save and verify
df = generate_tech_depth_data()
df.to_csv("decision_regret_dataset_v2.csv", index=False)
print("Tech-Depth Dataset v2 Generated.")
print(f"Regret Distribution:\n{df['regret'].value_counts(normalize=True)}")
