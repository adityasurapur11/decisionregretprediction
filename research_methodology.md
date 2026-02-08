# Research Methodology: Decision Regret Prediction (v2)

## 1. Feature Engineering & Mathematical Foundation

### A. Confidence Decay Model ($C$)
The confidence of a user is modeled as an exponential decay function of time, penalized by the complexity of the decision process (option switching).
$$C(t, s) = \max\left( \epsilon, (C_0 \cdot e^{-\lambda_{eff} \cdot t}) - (\alpha \cdot s^\beta) ight)$$
- $C_0$: Initial confidence ($\sim \mathcal{U}(0.8, 1.0)$).
- $\lambda_{eff}$: Effective decay rate, scaled by user's historical regret tendency ($\lambda_{eff} = \lambda_{base} \cdot (1 + R_{past})$).
- $s$: Course switch count.
- $\alpha, \beta$: Penalty coefficients for switching behavior.

### B. Confusion Index ($\chi$)
Measures cognitive friction when a user switches frequently but does not engage deeply with reviews.
$$\chi = \frac{s}{s_{max}} \cdot (1 - \frac{R_{scroll}}{R_{max}})$$

### C. Regret Probability Model ($P(R)$)
The ground truth for training was generated using a logit function to simulate real-world non-linear decision boundaries:
$$logit(R) = \omega_1(1-C) + \omega_2\chi + \omega_3 R_{past} + \omega_4 H_r + \delta_{context} - \gamma$$
Where $H_r$ is the hesitation ratio and $\gamma$ is the classification bias.

## 2. Model Architecture & Optimization
- **Algorithm:** Random Forest Classifier (Ensemble of 200 Estimators).
- **Optimization:** Hyperparameter tuning via Randomized Search (3-Fold CV).
- **Validation:** 5-Fold Stratified Cross-Validation on F1-Score to ensure robustness against class imbalance (73/27 split).
- **Top Predictors:**
    1. Confidence Score (24.5%)
    2. Regret Type (17.0%)
    3. Confusion Index (16.1%)

## 3. Inference & Intervention Strategy
The system classifies users into three risk tiers based on $P(R)$:
1. **Low Risk ($P(R) < 0.3$):** Seamless experience.
2. **Medium Risk ($0.3 \le P(R) < 0.6$):** Soft intervention (social proof, summary highlights).
3. **High Risk ($P(R) \ge 0.6$):** Hard intervention (forced comparison, decision cooldown).
