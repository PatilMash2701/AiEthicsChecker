# c_explainability_robustness.py
import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from typing import List, Dict, Any
from core_abstract import ModelAdapter, HAS_SHAP

# EXPLAINABILITY SUITES

def permutation_feature_importance(adapter: ModelAdapter, X: pd.DataFrame, y, n_repeats=10, random_state=0):
    """Permutation feature importance (how much shuffling each feature hurts performance)."""
    r = permutation_importance(adapter.model, X, y, n_repeats=n_repeats, 
                               random_state=random_state, n_jobs=1, scoring='accuracy')
    imp_df = pd.DataFrame({'features': X.columns, 'importance_mean': r.importances_mean})
    return imp_df.sort_values('importance_mean', ascending=False)

def shap_feature_importance(adapter: ModelAdapter, X: pd.DataFrame, sample_size=200):
    """SHAP feature importance (explain contribution of features)."""
    if not HAS_SHAP:
        return None
    
    # Import shap here to ensure local access if needed
    import shap 

    Xs = X.sample(min(len(X), sample_size), random_state=0)
    try:
        # Use a model-agnostic explainer if model is not directly supported
        if isinstance(adapter.model, (shap.DeepExplainer, shap.KernelExplainer, shap.TreeExplainer)):
             explainer = shap.Explainer(adapter.model, Xs)
        else:
             # Default to a tree-based or kernel explainer
             explainer = shap.Explainer(adapter.model.predict, Xs) 

        shap_values = explainer(Xs)
        # Use abs mean for importance
        mean_abs = np.abs(shap_values.values).mean(axis=0)
        imp_df = pd.DataFrame({'features': Xs.columns, 'shap_mean_abs': mean_abs})
        return imp_df.sort_values('shap_mean_abs', ascending=False)
    except Exception:
        return None
    
def counterfactual_toggle_rate(adapter: ModelAdapter, X: pd.DataFrame, sensitive_attr: str):
    """
    CounterFactual Toggle Rate: Flip sensitive attributes (e.g. gender 0->1)
    and measure how often prediction changes.
    """
    if sensitive_attr not in X.columns:
        return None
    
    X_cf = X.copy()
    # Check if binary (0 or 1) and flip
    if set(X[sensitive_attr].unique()) <= {0, 1}:
        X_cf[sensitive_attr] = 1 - X_cf[sensitive_attr]
    else:
        # Cannot reliably flip non-binary sensitive attribute for this simple test
        return None

    y_orig = adapter.predict(X)
    y_cf = adapter.predict(X_cf)
    # Calculate total change happened
    return np.mean(y_orig != y_cf) 

# ROBUSTNESS SUITES

def noise_flip_rate(adapter: ModelAdapter, X: pd.DataFrame, numeric_cols: List[str], noise_std=0.02, repeats=5):
    """Robustness: add random noise to numeric features and check prediction flips."""
    y_base = adapter.predict(X)
    flip_rates = []
    
    for i in range(repeats):
        X_noisy = X.copy()
        for c in numeric_cols:
            # Add noise scaled by the standard deviation of the column
            std_dev = X_noisy[c].std()
            noise_scale = noise_std * (std_dev + 1e-9) 
            X_noisy[c] += np.random.normal(scale=noise_scale, size=len(X_noisy))
            
        y_noisy = adapter.predict(X_noisy)
        # Prediction change rate: (y_base != y_noisy) is a boolean array, mean calculates the proportion of True values
        flip_rates.append(np.mean(y_base != y_noisy))
        
    return float(np.mean(flip_rates))

def clustering_stability(X: pd.DataFrame, n_clusters=5, perturb_std=0.01):
    """
    Robustness for clustering: perturb data and check clustering consistency (ARI).
    This is less relevant for a classification model audit but is included for completeness.
    """
    km1 = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto').fit_predict(X)
    xp = X + np.random.normal(scale=perturb_std, size=X.shape)
    km2 = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto').fit_predict(xp)
    return adjusted_rand_score(km1, km2)

# PRIVACY SUITES

def detect_unique_identifiers(X: pd.DataFrame, threshold=0.95) -> List[str]:
    """
    Privacy: Detect columns that might be unique identifiers (e.g., IDs, SSNs).
    Returns list of column names that have uniqueness ratio above threshold.
    """
    potential_ids = []
    for col in X.columns:
        if X[col].dtype in ['object', 'int64', 'float64']:
            unique_ratio = X[col].nunique() / len(X)
            if unique_ratio >= threshold:
                potential_ids.append(col)
    return potential_ids

def train_test_gap(y_train, y_test, y_pred_train, y_pred_test) -> Dict[str, float]:
    """
    Privacy/Performance: Measure the gap between train and test performance.
    Large gaps may indicate overfitting or data leakage.
    Returns a dictionary with accuracy gaps.
    """
    from sklearn.metrics import accuracy_score
    
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    gap = train_acc - test_acc
    
    return {
        'train_accuracy': float(train_acc),
        'test_accuracy': float(test_acc),
        'accuracy_gap': float(gap)
    }