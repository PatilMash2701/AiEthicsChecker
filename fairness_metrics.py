# b_fairness_metrics.py
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
from typing import List, Dict, Any

# Fairness Helper

def _group_apply(df: pd.DataFrame, group_col: str, pred_col: str) -> Dict[Any, Dict[str, Any]]:
    """
    Utility: calculate statistics (count, positive prediction rate)
    for each group in sensitive feature.
    """
    groups = df[group_col].unique()
    stats = {}
    for g in groups:
        sub = df[df[group_col] == g]
        stats[g] = {
            'count': len(sub),
            'pos_rate': sub[pred_col].mean()
        }
    return stats

def statistical_parity_differences(y_pred: np.ndarray, df: pd.DataFrame, sensitive_col: str):
    """
    Fairness metric 1: Difference in positive prediction rates
    between best and worst group.
    """
    df2 = df.copy()
    df2['_pred'] = y_pred
    stats = _group_apply(df2, sensitive_col, '_pred')
    pos_rates = [v['pos_rate'] for v in stats.values()]
    if not pos_rates:
        return 0.0, stats
    return max(pos_rates) - min(pos_rates), stats

def disparate_impact_ratio(y_pred: np.ndarray, df: pd.DataFrame, sensitive_col: str):
    """
    Fairness metric 2: Ratio of min group positive rate / max group positive rate.
    (Should be close to 1 if fair)
    """
    df2 = df.copy()
    df2['_pred'] = y_pred
    stats = _group_apply(df2, sensitive_col, '_pred')
    pos_rates = [v['pos_rate'] for v in stats.values()]
    if not pos_rates:
        return 1.0, stats
    eps = 1e-9
    max_rate = max(pos_rates)
    min_rate = min(pos_rates)
    ratio = min_rate / (max_rate + eps)
    return ratio, stats

def equalized_odds_difference(y_true: np.ndarray, y_pred: np.ndarray, df: pd.DataFrame, sensitive_col: str):
    """
    Fairness metric 3: Equalized odds
    Returns overall metrics: Type I error, Type II error, FPR, and TPR.
    """
    # Calculate overall metrics for the entire dataset
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    # Calculate overall metrics
    overall_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    overall_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    overall_type1 = overall_fpr
    overall_type2 = 1 - overall_tpr if overall_tpr is not None else 0.0
    
    # Return only the requested metrics
    return {
        'type1_error': float(overall_type1),
        'type2_error': float(overall_type2),
        'fpr': float(overall_fpr),
        'tpr': float(overall_tpr)
    }