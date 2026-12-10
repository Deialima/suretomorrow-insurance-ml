# 🛡️ SureTomorrow Insurance — ML Tasks & Privacy-Preserving Obfuscation

Four machine-learning tasks for the insurer "Protect Your Tomorrow", ending with a neat piece of linear algebra: how to obfuscate personal data **without hurting the model at all**.

## 📁 Data

5,000 customers × 5 columns (gender, age, income, family members, number of insurance payouts). Only 11.3% received at least one payout.

## 🔍 The Four Tasks

**1. Find similar customers (kNN).** Four combinations tested (Euclidean/Manhattan × scaled/unscaled). Without scaling, `income` (tens of thousands) completely dominates the distance and neighbors are chosen by income alone; with `MaxAbsScaler`, all features contribute in a balanced way.

**2. Predict whether a customer receives a payout (classification).** Scaled kNN reaches **F1 0.939 (k = 3)** on the test set, vs. 0.12 for a dummy model predicting at the base rate. Unscaled kNN collapses (best F1 0.65 at k = 1, falling below 0.04 for larger k) — a clean demonstration that scaling is essential for distance-based models.

**3. Predict the number of payouts (regression).** Linear Regression implemented from scratch via the normal equation, `w = (XᵀX)⁻¹Xᵀy`: **RMSE 0.344, R² 0.431**, identical with original and scaled features, as theory predicts.

**4. Protect personal data (obfuscation).** Features are multiplied by a random invertible matrix, `X' = XP`, making the original data unrecoverable without `P`. The notebook proves analytically — and confirms computationally — that predictions, RMSE and R² are **exactly unchanged** (differences ~10⁻⁹, pure floating-point rounding).

## 🧰 Technologies

Python · pandas · NumPy · scikit-learn · Seaborn · Matplotlib · Jupyter Notebook

## 👩‍💻 Author

**Andreia Medeiros Lima** — [GitHub](https://github.com/Deialima) · [LinkedIn](https://www.linkedin.com/in/andreia-m-lima)
