import pandas as pd
import os

class DataLoader:
    def __init__(self, filepath):
        self.filepath = filepath

    def load_data(self):
        """
        Loads the Credit Card Default dataset.
        Handles the specific header issue where the first row is X1, X2... and the second row has the real names.
        """
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"File not found at {self.filepath}")

        # Read the file. based on inspection, row 1 (index 1) contains the actual headers 'ID', 'LIMIT_BAL', etc.
        # We skip the first row (header=1)
        df = pd.read_csv(self.filepath, header=1)
        
        # Rename default payment column for clearer access
        df.rename(columns={'default payment next month': 'TARGET'}, inplace=True)
        
        return df

if __name__ == "__main__":
    # Test
    loader = DataLoader(r"e:\Aryan26\Credit_default_risk\data\raw\default_of_credit_card_clients.csv")
    df = loader.load_data()
    print(df.head())
    print(df.columns)
