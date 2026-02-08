# ======================================================
# Decision Regret Prediction - Advanced Model Training
# TECH DEPTH: Hyperparameter Tuning & Cross-Validation
# ======================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, f1_score
import joblib

# 1. LOAD DATASET
print("Loading v2 dataset...")
df = pd.read_csv("decision_regret_dataset_v2.csv")
X = df.drop("regret", axis=1)
y = df["regret"]

# 2. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. HYPERPARAMETER TUNING (Randomized Search)
print("Initiating Hyperparameter Optimization...")
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

rf = RandomForestClassifier(random_state=42)
search = RandomizedSearchCV(
    rf, param_distributions=param_dist, n_iter=10, 
    cv=3, verbose=1, random_state=42, n_jobs=-1, scoring='f1'
)

search.fit(X_train, y_train)
best_model = search.best_estimator_

print(f"\nBest Parameters: {search.best_params_}")

# 4. CROSS-VALIDATION
print("\nPerforming 5-Fold Cross-Validation...")
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='f1')
print(f"Mean F1-Score: {round(cv_scores.mean(), 4)} (+/- {round(cv_scores.std(), 4)})")

# 5. FINAL EVALUATION
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\n--- RESEARCH-GRADE PERFORMANCE REPORT ---")
print(f"Accuracy: {round(accuracy_score(y_test, y_pred) * 100, 2)}%")
print(f"F1-Score (Macro): {round(f1_score(y_test, y_pred, average='macro'), 4)}")
print(f"ROC-AUC Score: {round(roc_auc_score(y_test, y_prob), 4)}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# 6. FEATURE IMPORTANCE
importances = best_model.feature_importances_
feat_importance = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
feat_importance = feat_importance.sort_values(by='Importance', ascending=False)
print("\nTop Predictors (Tech Depth):")
print(feat_importance)

# 7. SAVE MODEL
joblib.dump(best_model, "regret_prediction_model_v2.pkl")
print("\nModel v2 saved successfully.")
