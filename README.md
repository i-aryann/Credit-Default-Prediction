# Credit Default Risk Prediction

## 📌 Project Overview
Credit default risk modeling is a critical task for financial institutions. This project aims to predict the likelihood of a customer defaulting on their credit card payment in the *next month* based on their demographic data and 6-month transaction history.

**Objective**: Maximize the identification of high-risk customers (Recall) while maintaining a reasonable precision to avoid unnecessary declines (risk of losing business).

## 🚀 Business Features
Unlike standard Kaggle approaches, this project focuses on **meaningful financial ratios** used in actual credit risk assessment:
- **Utilization Ratio**: Percentage of credit limit currently used.
- **Payment-to-Balance Ratio**: How much of the outstanding debt is paid off each month.
- **Delinquency Trend**: Is the customer's payment delay increasing or decreasing over time?
- **Spending Volatility**: Stability of the customer's spending.

## 🛠️ Technology Stack
- **Python 3.8+**
- **XGBoost**: For high-performance gradient boosting.
- **Scikit-Learn**: For evaluation metrics and preprocessing.
- **Pandas/NumPy**: For data manipulation.
- **SHAP (Shapley Additive Explanations)**: For model interpretability (why was a customer flagged?).

## 📂 Project Structure
```beat
├── data/
│   ├── raw/            # Original dataset
│   ├── processed/      # Engineered features
├── notebooks/
│   ├── 1_Exploration.ipynb   # Initial EDA
│   ├── 2_Modeling.ipynb      # Deep dive into modeling & SHAP
├── src/
│   ├── data_loader.py  # Data ingestion
│   ├── features.py     # Feature engineering logic
│   ├── model_trainer.py # Training & Evaluation
│   ├── main.py         # End-to-end pipeline
├── models/             # Saved model artifacts
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## 📊 Results & Evaluation
The model is evaluated using **AUC-ROC** and **Recall**.
- **Assessment**: We prioritize *Recall* on the positive class (defaulters) to minimize financial loss from defaults.
- **Handling Imbalance**: The dataset is imbalanced (~22% defaults). We use `scale_pos_weight` in XGBoost to penalize false negatives more heavily.

## ⚡ How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the full pipeline:
   ```bash
   python src/main.py
   ```

## 📝 Future Improvements
- **Threshold Tuning**: Adjust the probability threshold based on the specific cost-benefit matrix of the bank.
- **Deployment**: Serve the model via a REST API (FastAPI) for real-time scoring.
