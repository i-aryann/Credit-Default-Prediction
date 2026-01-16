import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add current directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from features import FeatureEngineer
from model_trainer import ModelTrainer

def main():
    # 1. Load Data
    print("Loading data...")
    raw_data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'raw', 'default_of_credit_card_clients.csv')
    loader = DataLoader(raw_data_path)
    df = loader.load_data()
    print(f"Data loaded: {df.shape}")

    # 2. Feature Engineering
    print("Engineering features...")
    engineer = FeatureEngineer(df)
    df_processed = engineer.create_features()
    print(f"Features created: {df_processed.shape}")
    
    # Save processed data for inspection
    processed_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'processed', 'processed_data.csv')
    df_processed.to_csv(processed_path, index=False)
    print(f"Processed data saved to {processed_path}")

    # 3. Model Training
    print("Training model...")
    trainer = ModelTrainer(df_processed, target_col='TARGET')
    trainer.split_data()
    trainer.train_baseline()

    # 4. Evaluation
    metrics = trainer.evaluate()
    
    # 5. Feature Importance
    importance_df = trainer.get_feature_importance()
    print("\nTop 10 Important Features:")
    print(importance_df.head(10))
    
    # Save Model
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'xgb_baseline.pkl')
    trainer.save_model(model_path)

if __name__ == "__main__":
    main()
