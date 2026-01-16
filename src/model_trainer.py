import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
import joblib

class ModelTrainer:
    def __init__(self, df, target_col='TARGET'):
        self.df = df
        self.target_col = target_col
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def split_data(self, test_size=0.2, random_state=42):
        X = self.df.drop(self.target_col, axis=1)
        y = self.df[self.target_col]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_baseline(self):
        """
        Trains a baseline XGBoost model.
        """
        # Calculate scale_pos_weight for imbalance
        ratio = float(np.sum(self.y_train == 0)) / np.sum(self.y_train == 1)
        
        self.model = xgb.XGBClassifier(
            objective='binary:logistic',
            scale_pos_weight=ratio,
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            eval_metric='auc',
            use_label_encoder=False,
            random_state=42
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("Baseline model trained.")

    def evaluate(self):
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        y_pred = self.model.predict(self.X_test)
        y_prob = self.model.predict_proba(self.X_test)[:, 1]
        
        metrics = {
            'Accuracy': accuracy_score(self.y_test, y_pred),
            'Precision': precision_score(self.y_test, y_pred),
            'Recall': recall_score(self.y_test, y_pred),
            'F1': f1_score(self.y_test, y_pred),
            'AUC': roc_auc_score(self.y_test, y_prob)
        }
        
        print("\nModel Evaluation Metrics:")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
            
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        return metrics

    def get_feature_importance(self):
        if self.model is None:
            raise ValueError("Model not trained yet.")
        return pd.DataFrame({
            'Feature': self.X_train.columns,
            'Importance': self.model.feature_importances_
        }).sort_values(by='Importance', ascending=False)
    
    def save_model(self, path):
        if self.model:
            joblib.dump(self.model, path)
            print(f"Model saved to {path}")
