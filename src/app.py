import streamlit as st
import pandas as pd
import joblib
import os
import sys

# Add current directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from features import FeatureEngineer

# Page Configuration
st.set_page_config(
    page_title="Credit Risk Analyzer",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Model (Cached)
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'xgb_baseline.pkl')
    if not os.path.exists(model_path):
        st.error("Model not found! Please run training pipeline first.")
        return None
    try:
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Header
st.title("🏦 Credit Default Risk Analyzer")
st.markdown("""
This tool predicts the probability of credit default based on demographic data and the last 6 months of financial history.
""")

# --- Sidebar: Global Demographics ---
st.sidebar.header("Customer Profile")

limit_bal = st.sidebar.number_input("Total Credit Limit ($)", min_value=1000, max_value=1000000, value=50000, step=1000)
age = st.sidebar.slider("Age", 18, 80, 30)
sex = st.sidebar.selectbox("Gender", options=[1, 2], format_func=lambda x: "Male" if x==1 else "Female")
education = st.sidebar.selectbox("Education", options=[1, 2, 3, 4], 
                               format_func=lambda x: {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}[x])
marriage = st.sidebar.selectbox("Marital Status", options=[1, 2, 3], 
                              format_func=lambda x: {1: "Married", 2: "Single", 3: "Others"}[x])

# --- Main Content: Monthly History Cards ---
st.header("Financial History (Last 6 Months)")
st.caption("Please enter the details for each month below.")

# Dictionary to store collected inputs
history_data = {}

# Configuration regarding the 6 months mapping
# Label, Bill_Suffix, Pay_Amt_Suffix, Pay_Status_Suffix
months_config = [
    ("Last Month", 1, 1, '0'),          # Sept
    ("2nd Last Month", 2, 2, '2'),      # Aug
    ("3rd Last Month", 3, 3, '3'),      # Jul
    ("4th Last Month", 4, 4, '4'),      # Jun
    ("5th Last Month", 5, 5, '5'),      # May
    ("6th Last Month", 6, 6, '6')       # Apr
]

# Repayment Status Options map
pay_status_options = {
    -2: "No consumption",
    -1: "Paid Duly",
    0: "Revolving Credit",
    1: "Payment delay 1 month",
    2: "Payment delay 2 months",
    3: "Payment delay 3 months",
    4: "Payment delay 4 months",
    5: "Payment delay 5 months",
    6: "Payment delay 6 months",
    7: "Payment delay 7 months",
    8: "Payment delay 8 months"
}

# Create a card (expander) for each month
for label, bill_suf, pay_suf, status_suf in months_config:
    with st.expander(f"📅 {label}", expanded=(bill_suf==1)):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # First ask credit limit used (Bill Amount)
            bill_val = st.number_input(
                f"Bill Amount / Credit Used ($)", 
                min_value=0, 
                value=1000, 
                key=f"bill_{bill_suf}",
                help=f"Amount of bill statement for {label}"
            )
            history_data[f'BILL_AMT{bill_suf}'] = bill_val

        with col2:
            # Due bill repayed in... (Payment Status)
            # Default to 0 (Revolving) or -1 (Paid)
            status_val = st.selectbox(
                "Payment Status",
                options=list(pay_status_options.keys()),
                format_func=lambda x: pay_status_options[x],
                index=2, # Default to 0: Revolving
                key=f"status_{status_suf}",
                help="When was the payment for this bill made?"
            )
            history_data[f'PAY_{status_suf}'] = status_val

        with col3:
            # Amount paid
            pay_val = st.number_input(
                f"Amount Paid ($)", 
                min_value=0, 
                value=0, 
                key=f"pay_amt_{pay_suf}",
                help=f"Amount paid in {label}"
            )
            history_data[f'PAY_AMT{pay_suf}'] = pay_val

# Construct the input dictionary for the model
input_data = {
    'ID': 0, # Placeholder
    'LIMIT_BAL': limit_bal,
    'SEX': sex,
    'EDUCATION': education,
    'MARRIAGE': marriage,
    'AGE': age,
    **history_data
}

# --- Action Section ---
st.divider()
col_btn, col_metric = st.columns([1, 2])

with col_btn:
    analyze_btn = st.button("Analyze Risk", type="primary", use_container_width=True)

if analyze_btn:
    if model:
        try:
            # Preprocess
            df_raw = pd.DataFrame([input_data])
            engineer = FeatureEngineer(df_raw)
            df_processed = engineer.create_features()
            
            # Align columns with model expectation
            # XGBoost requires columns to be in the exact same order as training
            if hasattr(model, 'get_booster'):
                model_features = model.get_booster().feature_names
                if model_features:
                    # Reorder columns. This might raise KeyError if we are missing features,
                    # which is surprisingly good for debugging.
                    df_processed = df_processed[model_features]
            
            # Predict
            prob = model.predict_proba(df_processed)[:, 1][0]
            
            # Display Results
            st.write("### Risk Assessment")
            
            # Display gauge-like metric
            if prob > 0.5:
                st.error(f"🔴 **HIGH RISK**\n\nDefault Probability: {prob:.2%}")
            elif prob > 0.2:
                st.warning(f"🟡 **MODERATE RISK**\n\nDefault Probability: {prob:.2%}")
            else:
                st.success(f"🟢 **LOW RISK**\n\nDefault Probability: {prob:.2%}")
                
            st.progress(float(prob))

            with st.expander("Show Details"):
                st.write("Input Data:")
                st.json(input_data)
                
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")
            st.write("Please check inputs and try again.")
