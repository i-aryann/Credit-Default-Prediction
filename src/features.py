import pandas as pd
import numpy as np

class FeatureEngineer:
    def __init__(self, df):
        self.df = df.copy()

    def create_features(self):
        """
        Main method to drive feature engineering.
        """
        self._create_utilization_features()
        self._create_payment_ratio_features()
        self._create_trend_features()
        self._create_interaction_features()
        
        # Drop ID as it's not predictive
        if 'ID' in self.df.columns:
            self.df.drop('ID', axis=1, inplace=True)
            
        return self.df

    def _create_utilization_features(self):
        """
        Credit Utilization: Bill Amount / Limit Balance.
        High utilization is often associated with higher risk.
        """
        # Bill columns: BILL_AMT1 to BILL_AMT6
        bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
        
        for col in bill_cols:
            self.df[f'UTIL_{col}'] = self.df[col] / self.df['LIMIT_BAL']
            
        # Summary utilization statistics
        util_cols = [f'UTIL_{col}' for col in bill_cols]
        self.df['AVG_UTILIZATION'] = self.df[util_cols].mean(axis=1)
        self.df['MAX_UTILIZATION'] = self.df[util_cols].max(axis=1)
        
        # Utilization Growth (Recent vs Oldest)
        # BILL_AMT1 is Sept (Recent), BILL_AMT6 is April (Oldest)
        self.df['UTIL_GROWTH'] = self.df['UTIL_BILL_AMT1'] - self.df['UTIL_BILL_AMT6']

    def _create_payment_ratio_features(self):
        """
        Payment Ratio: Pay Amount / Bill Amount (lagged).
        We compare PAY_AMT1 (paid in Sept) against BILL_AMT2 (Bill for Aug).
        Actually in this dataset:
        PAY_AMT1 is payment made in Sept.
        BILL_AMT1 is bill statement in Sept.
        Usually payment is for the previous month's bill, or partial payment of current.
        A simple ratio: PAY_AMT / BILL_AMT (add epsilon to avoid div by zero)
        """
        for i in range(1, 7):
            bill_col = f'BILL_AMT{i}'
            pay_col = f'PAY_AMT{i}'
            # Adding a small epsilon to avoid division by zero
            self.df[f'PAY_RATIO_{i}'] = self.df[pay_col] / (self.df[bill_col].replace(0, 0.01))

        # Average Payment Ratio
        ratio_cols = [f'PAY_RATIO_{i}' for i in range(1, 7)]
        self.df['AVG_PAY_RATIO'] = self.df[ratio_cols].mean(axis=1)

    def _create_trend_features(self):
        """
        Analyze trends in Repayment Status (PAY_x).
        PAY_x: -1=pay duly, 1=1 month delay, 2=2 months delay...
        We want to see if delay is increasing.
        """
        # Columns: PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6
        # Note: Dataset typically skips PAY_1. PAY_0 is September.
        pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
        
        # Check which columns actually exist
        existing_pay_cols = [c for c in pay_cols if c in self.df.columns]
        
        # 1. Total months delayed (sum of positive values only)
        # We clamp negative values to 0 for this calculation
        temp_pay = self.df[existing_pay_cols].clip(lower=0)
        self.df['TOTAL_DELAY_MONTHS'] = temp_pay.sum(axis=1)
        self.df['MAX_DELAY_MONTHS'] = temp_pay.max(axis=1)
        
        # 2. Is recent behavior worse than older? (Sept vs April)
        # PAY_0 (Sept) vs PAY_6 (April)
        if 'PAY_0' in self.df.columns and 'PAY_6' in self.df.columns:
            self.df['DELAY_TREND'] = self.df['PAY_0'] - self.df['PAY_6']

    def _create_interaction_features(self):
        """
        Business interactions:
        - Balance to Limit: remaining balance / limit
        """
        self.df['BALANCE_TO_LIMIT'] = (self.df['BILL_AMT1'] - self.df['PAY_AMT1']) / self.df['LIMIT_BAL']
