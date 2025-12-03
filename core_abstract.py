# a_core_abstractions.py
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from scipy.special import expit

# SHAP IS optional (for explainability)
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False
    
# Core Abstractions

@dataclass
class DataSpec:
    """Defines the metadata for the dataset and task."""
    task: str
    sensitive_attrs: List[str]
    target_col: Optional[str] = 'y'
    numeric_features: Optional[List[str]] = None
    # numeric_features: list of numeric features (needed for noise/robustness tests)

class ModelAdapter:
    """Wraps a scikit-learn model to provide a consistent interface."""
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        return self.model.fit(X, y)
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Returns confidence scores [prob_class_0, prob_class_1].
        Handles models that only expose decision_function.
        """
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        elif hasattr(self.model, "decision_function"):
            df = self.model.decision_function(X)
            # Use sigmoid (expit) to convert decision scores to probabilities
            probs = expit(df) 
            return np.vstack([1 - probs, probs]).T
        return None

# Utility for main runner
def convert_keys_to_str(obj):
    """Recursively converts dict keys to strings for clean JSON printing."""
    if isinstance(obj, dict):
        return {str(k): convert_keys_to_str(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_keys_to_str(i) for i in obj]
    else:
        return obj