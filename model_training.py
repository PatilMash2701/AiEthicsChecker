# e_model_training.py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from typing import Tuple, Dict, Any, List

# Import ModelAdapter from core abstractions
from core_abstract import ModelAdapter 

def make_synthetic_with_sensitive(n=2000, random_state=0) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Generate synthetic binary classification dataset with a sensitive attribute (gender)
    correlated with the label (to simulate bias).
    """
    # Create classification features and target
    X, y = make_classification(n_samples=n, n_features=6, n_informative=4, n_redundant=0, 
                               n_clusters_per_class=1, flip_y=0.01, class_sep=1.0, 
                               random_state=random_state)
    dfx = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    
    # Create sensitive attribute 'gender' correlated with the label y
    rng = np.random.RandomState(random_state)
    # Sensitive attribute is more likely to be 1 when y is 1 (simulating historical bias)
    sensitive = (rng.rand(n) < (0.3 + 0.4 * (y == 1))).astype(int) 
    dfx['gender'] = sensitive
    
    return dfx, y

def train_baseline_model(X_full: pd.DataFrame, y_full: np.ndarray, 
                         sensitive_attrs: List[str]) -> Tuple[ModelAdapter, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """
    Prepares data, trains a RandomForestClassifier, and returns the trained adapter 
    and the train/test splits.
    """
    # Features used for training (excluding the sensitive attribute)
    X_train_cols = X_full.drop(columns=sensitive_attrs, errors='ignore')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y_full, test_size=0.4, random_state=0, stratify=y_full
    )

    # 1. Train Model
    # The model should not see the sensitive attribute during training
    model = RandomForestClassifier(random_state=0, n_estimators=50, max_depth=8)
    adapter = ModelAdapter(model)
    
    # Drop sensitive attribute from training data BEFORE fitting
    adapter.fit(X_train.drop(columns=sensitive_attrs, errors='ignore'), y_train) 

    print("✅ Model Training Complete (RandomForestClassifier)")
    print(f"Features used for training: {list(X_train_cols.columns)}")

    return adapter, X_train, y_train, X_test, y_test

if __name__ == "__main__":
    # Example usage for testing
    df_data, y_target = make_synthetic_with_sensitive()
    sensitive_features = ['gender']
    
    adapter, X_tr, y_tr, X_ts, y_ts = train_baseline_model(df_data, y_target, sensitive_features)
    
    # Check baseline accuracy
    baseline_acc = adapter.model.score(X_ts.drop(columns=sensitive_features, errors='ignore'), y_ts)
    print(f"Baseline Test Accuracy: {baseline_acc:.4f}")