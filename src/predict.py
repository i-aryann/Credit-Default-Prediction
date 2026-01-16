import joblib
import pandas as pd
import numpy as np
import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from features import FeatureEngineer

def load_model():
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'xgb_baseline.pkl')
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found! Run src/main.py first to train the model.")
    return joblib.load(model_path)

def get_sample_customer():
    """
    Returns a dictionary representing a raw customer record.
    This simulates data coming from a banking system/API.
    """
    # This represents a risky customer (high utilization, delayed payments)
    return {
        'ID': 99999,
        'LIMIT_BAL': 50000,
        'SEX': 1,
        'EDUCATION': 2,
        'MARRIAGE': 1,
        'AGE': 35,
        'PAY_0': 2,      # 2 months delay in Sept (Risky!)
        'PAY_2': 0,
        'PAY_3': 0,
        'PAY_4': 0,
        'PAY_5': 0,
        'PAY_6': 0,
        'BILL_AMT1': 48000, # Almost maxed out
        'BILL_AMT2': 47500,
        'BILL_AMT3': 47000,
        'BILL_AMT4': 46500,
        'BILL_AMT5': 46000,
        'BILL_AMT6': 45500,
        'PAY_AMT1': 1000,   # Minimum payment only
        'PAY_AMT2': 1000,
        'PAY_AMT3': 1000,
        'PAY_AMT4': 1000,
        'PAY_AMT5': 1000,
        'PAY_AMT6': 1000
    }

def predict_customer(customer_data):
    print("--- 🏦 Processing New Credit Application ---")
    
    # 1. Convert to DataFrame (Pretend this is a batch of 1 or more)
    df_raw = pd.DataFrame([customer_data])
    print(f"Customer Profile: Limit=${df_raw['LIMIT_BAL'].values[0]}, Status={df_raw['PAY_0'].values[0]}")

    # 2. Feature Engineering (Must match training exactly)
    engineer = FeatureEngineer(df_raw)
    df_processed = engineer.create_features()
    
    # Ensure columns match model expectation
    # (In a real pro system, we'd have a schema validator here)
    
    # 3. Load Model & Predict
    model = load_model()
    
    # Probability of Default (Class 1)
    probability = model.predict_proba(df_processed)[:, 1][0]
    
    # Prediction (using default threshold of 0.5, though we might tune this)
    prediction = model.predict(df_processed)[0]
    
    print("\n--- 📊 Risk Assessment Result ---")
    print(f"Default Probability: {probability:.2%}")
    print(f"Risk Tier: {'🔴 HIGH RISK' if probability > 0.5 else '🟢 LOW RISK'}")
    
    if probability > 0.5:
        print("Recommendation: DECLINE or Manual Review")
    else:
        print("Recommendation: APPROVE")

if __name__ == "__main__":
    sample = get_sample_customer()
    predict_customer(sample)
