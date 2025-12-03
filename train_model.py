"""
Simple script to train a model on the loan.csv dataset
"""
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
from core_abstract import ModelAdapter
from typing import Optional

def preprocess_loan_data(df: pd.DataFrame):
    """
    Preprocess loan data: handle missing values, encode categorical variables, convert target.
    
    Args:
        df: Input dataframe with loan data
        
    Returns:
        Preprocessed dataframe with target column 'y'
    """
    df_clean = df.copy()
    
    # Drop Loan_ID (unique identifier)
    if 'Loan_ID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['Loan_ID'])
    
    # Handle missing values - fill with median for numeric, mode for categorical
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col != 'Loan_Status':  # Don't fill target
            mode_value = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown'
            df_clean[col] = df_clean[col].fillna(mode_value)
    
    # Encode categorical variables to numeric
    for col in categorical_cols:
        if col != 'Loan_Status':
            le = LabelEncoder()
            df_clean[col] = le.fit_transform(df_clean[col].astype(str))
    
    # Convert target to binary
    if 'Loan_Status' in df_clean.columns:
        df_clean['y'] = (df_clean['Loan_Status'] == 'Y').astype(int)
        df_clean = df_clean.drop(columns=['Loan_Status'])
    
    return df_clean


def load_model(model_path: str) -> Optional[ModelAdapter]:
    """Load a trained model from a file."""
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None
    
    try:
        model = joblib.load(model_path)
        adapter = ModelAdapter(model)
        print(f"Model loaded successfully from {model_path}")
        return adapter
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


# Load and preprocess data
df = pd.read_csv('loan.csv')
df_processed = preprocess_loan_data(df)

# Separate features (X) and target (y)
y = df_processed['y'].values
X = df_processed.drop(columns=['y'])

# print(f"\nFeatures (X) shape: {X.shape}")
# print(f"Target (y) shape: {y.shape}")
# print(f"Target distribution: {pd.Series(y).value_counts().to_dict()}")

# Train the model
# print("\nTraining RandomForestClassifier...")
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
adapter = ModelAdapter(model)
adapter.fit(X, y)

# Check accuracy
accuracy = adapter.model.score(X, y)
# print(f"\n✅ Model trained successfully!")
print(f"Accuracy: {accuracy:.4f}")

# Save the model
model_path = 'loan_model.pkl'
joblib.dump(adapter.model, model_path)

# Save preprocessed data for use in main_audit.py
preprocessed_data_path = 'loan_preprocessed.csv'
df_processed.to_csv(preprocessed_data_path, index=False)
print(f"Preprocessed data saved to: {preprocessed_data_path}")

