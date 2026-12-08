# Comparative Analysis of Machine Learning Algorithms for CKD Risk Prediction

A comprehensive machine learning benchmark comparing eight classical classification algorithms against an Artificial Neural Network (ANN) for predicting Chronic Kidney Disease (CKD) using clinical tabular data.

---

## 📌 Overview
Early detection of Chronic Kidney Disease helps prevent kidney failure and cardiovascular complications. This project implements an end-to-end binary classification pipeline on the **UCI Chronic Kidney Disease Dataset** (400 patient records, 25 columns) to evaluate:
1. How **class balancing (SMOTENC)** and **feature selection** impact model accuracy on small medical datasets.
2. Whether a **deep learning baseline (ANN)** offers statistically significant advantages over classical and ensemble models relative to its computational tuning cost.

---

## 🛠️ Methodology & Pipeline
* **Data Cleaning & Imputation:** Standardized column mappings, sanitized string/tab anomalies, and filled missing values using **5-Neighbor KNN Imputation (`KNNImputer`)** with rounding for nominal features.
* **Dataset Variants Evaluated:**
  1. **Unbalanced Dataset:** `400 × 24` (250 CKD vs. 150 Non-CKD)
  2. **Balanced Dataset (SMOTENC):** `500 × 24` (250 CKD vs. 250 Non-CKD using SMOTE for Nominal and Continuous features)
  3. **Feature-Selected Dataset:** `500 × 14` (Top 14 predictors selected via **Information Gain**, **Gain Ratio**, and **Pearson Correlation**: `hemo`, `pcv`, `rbcc`, `sc`, `sg`, `al`, `bgr`, `rbc`, `sod`, `bu`, `pot`, `htn`, `wbcc`, `dm`)
* **Normalization & Tuning:** Applied `MinMaxScaler` and tuned hyperparameters across all models using `GridSearchCV`.
* **Evaluation & Statistical Testing:** Measured Accuracy, Precision, Recall, F1-Score, and ROC-AUC using **10-fold stratified cross-validation**, followed by pairwise **paired *t*-tests** across all 36 model pairs.

---

## 📊 Experimental Results (10-Fold Stratified Cross-Validation)

| Model | Unbalanced Acc (%) | Balanced Acc (%) | Feature-Selected Acc (%) | Feature-Selected F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **AdaBoost** | **98.00** | **97.80** | **98.20** | **98.18** |
| **Logistic Regression** | 97.00 | **97.80** | 97.80 | 97.76 |
| **ANN (MLP)** | 97.75 | 97.40 | 97.20 | 97.13 |
| **Random Forest** | 96.50 | 97.40 | 97.40 | 97.35 |
| **SVM** | 97.50 | 97.20 | 97.40 | 97.35 |
| **XGBoost** | 96.50 | 97.00 | 97.20 | 97.20 |
| **KNN** | 96.00 | 96.40 | 97.00 | 96.95 |
| **Decision Tree** | 95.25 | 96.20 | 94.80 | 94.80 |
| **Naive Bayes** | 93.75 | 94.60 | 95.00 | 94.78 |

* **ANN ROC-AUC:** Achieved **0.994** on both the Unbalanced and SMOTENC-Balanced datasets, and **0.990** on the Feature-Selected dataset.

---

## 🔍 Key Findings
* **Top Performers:** **AdaBoost** achieved the highest accuracy across all three dataset variants (**98.0%**, **97.8%**, and **98.2%**), tying with Logistic Regression on the balanced dataset.
* **Statistical Equivalence:** Paired *t*-tests ($p < 0.05$) confirmed that **AdaBoost, Random Forest, SVM, Logistic Regression, XGBoost, and ANN** are statistically indistinguishable from one another across all variants, while significantly outperforming Naive Bayes.
* **Efficiency Trade-off:** The ANN required ~9–10 minutes of hyperparameter grid search per variant without providing a statistically significant accuracy gain over classical ensemble models.
* **Preprocessing Impact:** SMOTENC balancing and feature selection altered accuracy by less than 1 percentage point for most models.

---

## 💻 Tech Stack
* **Language:** Python 3.10
* **Libraries:** `scikit-learn`, `xgboost`, `imbalanced-learn` (SMOTENC), `scipy`, `pandas`, `numpy`, `matplotlib`, `ucimlrepo`

---

## 📚 Reference & Disclaimer
* **Methodology Reference:** W. Yang, N. Ahmed, and A. L. C. Barczak, *"Comparative Analysis of Machine Learning Algorithms for CKD Risk Prediction,"* IEEE Access, vol. 12, pp. 171205–171220, 2024.
* **Disclaimer:** This project is an academic machine learning benchmark using publicly available UCI data and is not intended for clinical diagnosis.
