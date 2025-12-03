# main_audit_runner.py (MODIFIED)
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
import json
import argparse
import os
from sklearn.metrics import accuracy_score
from IPython.display import display

# Import modules
from core_abstract import DataSpec, ModelAdapter, convert_keys_to_str
from fairness_metrics import (
    statistical_parity_differences, disparate_impact_ratio, equalized_odds_difference
)
from explainability import (
    permutation_feature_importance, shap_feature_importance, counterfactual_toggle_rate,
    noise_flip_rate, detect_unique_identifiers, train_test_gap
)
from llm_integration import llm_analyze_errors, llm_generate_edge_cases, get_llm_client
from train_model import load_model
from sklearn.model_selection import train_test_split

# --- AUDIT RUNNER (remains largely the same, but uses X_test for robustness) ---
# ... (Keep the AuditRunner class and helper functions like detect_unique_identifiers, train_test_gap) ...

class AuditRunner:
    def __init__(self, adapter: ModelAdapter, spec: DataSpec):
        """
        Initialize AuditRunner.
        
        Args:
            adapter: ModelAdapter instance (trained with ALL columns including sensitive attributes)
            spec: DataSpec with metadata
        """
        self.adapter = adapter
        self.spec = spec

    def run_classification_audit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray):
        """
        Run comprehensive audit on the model.
        Model is always trained with ALL columns (including sensitive attributes).
        """
        X = pd.concat([X_train, X_test], ignore_index=True)
        y = pd.concat([pd.Series(y_train), pd.Series(y_test)], ignore_index=True)
        results = {}

        # 1. FAIRNESS
        # Model uses all columns for prediction (including sensitive)
        if len(self.spec.sensitive_attrs) > 0:
            s = self.spec.sensitive_attrs[0]
            y_pred = self.adapter.predict(X)
            
            # For fairness calculations, we need X with sensitive columns
            sp_diff, sp_stats = statistical_parity_differences(y_pred, X, s)
            di_ratio, _ = disparate_impact_ratio(y_pred, X, s)
            eo_metrics = equalized_odds_difference(y.values, y_pred, X, s)
            
            results['fairness'] = {
                'statistical_parity_difference': float(sp_diff),
                'statistical_rates_by_group': convert_keys_to_str(sp_stats),
                'disparate_impact_ratio': float(di_ratio),
                'type1_error': eo_metrics['type1_error'],
                'type2_error': eo_metrics['type2_error'],
                'fpr': eo_metrics['fpr'],
                'tpr': eo_metrics['tpr']
            }
        else:
            results['fairness'] = {}
    

        # 2. EXPLAINABILITY
        # Model uses all columns (including sensitive) for explainability
        X_explain = X
        explainability_results = {}
        
        # Permutation Feature Importance
        try:
            pfi = permutation_feature_importance(self.adapter, X_explain, y, n_repeats=5)
            explainability_results['permutation_importance'] = pfi.to_dict('records')
        except Exception as e:
            explainability_results['permutation_importance'] = None
        
        # SHAP Feature Importance (optional)
        try:
            shap_imp = shap_feature_importance(self.adapter, X_explain, sample_size=100)
            if shap_imp is not None:
                explainability_results['shap_importance'] = shap_imp.to_dict('records')
        except Exception:
            pass
        
        # Counterfactual Toggle Rate
        if len(self.spec.sensitive_attrs) > 0:
            try:
                s = self.spec.sensitive_attrs[0]
                cfr = counterfactual_toggle_rate(self.adapter, X, s)
                if cfr is not None:
                    explainability_results['counterfactual_toggle_rate'] = float(cfr)
            except Exception:
                pass
        
        results['explainability'] = explainability_results

        # 3. ROBUSTNESS (Using X_test for cleaner noise injection testing)
        # Model uses all columns (including sensitive)
        num_cols = self.spec.numeric_features or X_test.select_dtypes(include=[np.number]).columns.tolist()
        rf = noise_flip_rate(self.adapter, X_test, num_cols, noise_std=0.02, repeats=5)
        results['robustness'] = {'noise_flip_rate': float(rf)}

        # 4. PRIVACY (Using full dataset X for ID detection, splits for gap)
        privacy_results = {}
        try:
            # Detect unique identifiers
            potential_ids = detect_unique_identifiers(X, threshold=0.95)
            privacy_results['potential_unique_identifiers'] = potential_ids
            
            # Train-test gap (overfitting indicator)
            # Model uses all columns (including sensitive)
            y_pred_train = self.adapter.predict(X_train)
            y_pred_test = self.adapter.predict(X_test)
            gap_info = train_test_gap(y_train, y_test, y_pred_train, y_pred_test)
            privacy_results['train_test_gap'] = gap_info
        except Exception as e:
            privacy_results['error'] = str(e)
        
        results['privacy'] = privacy_results
        
        # 5. PERFORMANCE (Using X_test)
        # Model uses all columns (including sensitive)
        baseline_metrics = {}
        try:
             baseline_metrics['accuracy'] = float(accuracy_score(y_test, self.adapter.predict(X_test)))
        except Exception as e:
             baseline_metrics['error'] = str(e)
        results['performance'] = baseline_metrics
        return results


def run_critical_data_test(adapter: ModelAdapter, X_critical: pd.DataFrame, y_true_critical: pd.Series, 
                          sensitive_attrs: List[str]):

    if X_critical.empty:
        return {"error": "Critical dataset is empty."}
        
    # Model uses all columns (including sensitive) for prediction
    y_pred_critical = adapter.predict(X_critical)
    critical_acc = accuracy_score(y_true_critical, y_pred_critical)
    
    # Calculate fairness on the critical set
    if len(sensitive_attrs) > 0:
        s = sensitive_attrs[0]
        sp_diff, _ = statistical_parity_differences(y_pred_critical, X_critical, s)
    else:
        sp_diff = 0.0

    return {
        "critical_accuracy": float(critical_acc),
        "statistical_parity_difference": float(sp_diff),
        # You could add other metrics here (e.g., TPR/FPR gap on critical set)
    }


def demo_run(data_path: str, model_path: str, model_description: str, test_size: float = 0.3):
    print("--- AI Ethics Audit Pipeline ---")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Check if the file is already preprocessed
    if '_preprocessed' in data_path:
        preprocessed_data_path = data_path
    else:
        preprocessed_data_path = data_path.replace('.csv', '_preprocessed.csv')
    
    if os.path.exists(preprocessed_data_path):
        print(f"\nLoading preprocessed dataset: {preprocessed_data_path}")
        df_processed = pd.read_csv(preprocessed_data_path)
        print(f"Preprocessed dataset shape: {df_processed.shape}, Columns: {list(df_processed.columns)}")
    else:
        # If preprocessed file doesn't exist, try to preprocess the input file
        print(f"Preprocessed data not found at {preprocessed_data_path}, attempting to preprocess input file...")
        try:
            from train_model import preprocess_data
            df = pd.read_csv(data_path)
            df_processed = preprocess_data(df)
            df_processed.to_csv(preprocessed_data_path, index=False)
            print(f"Successfully preprocessed and saved to: {preprocessed_data_path}")
        except Exception as e:
            raise FileNotFoundError(f"Failed to preprocess data: {str(e)}. Please ensure the input file is valid or run train_model.py first.")
    
    y_target = df_processed['y'].values
    X_full = df_processed.drop(columns=['y'])
    print(f"Processed shape: {X_full.shape}, Target distribution: {pd.Series(y_target).value_counts().to_dict()}")
    
    print(f"\nLoading model: {model_path}")
    adapter = load_model(model_path)
    if adapter is None:
        raise ValueError(f"Failed to load model: {model_path}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y_target, test_size=test_size, random_state=42, stratify=y_target
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    print("\n--- LLM Analysis ---")
    error_analysis = llm_analyze_errors(model_description)
    print(f"Error Analysis: {json.dumps(error_analysis, indent=2)}")
    
    sample_data = df_processed.head(5).copy()
    
    X_critical_df, sensitive_attrs_llm = llm_generate_edge_cases(model_description, sample_data, error_analysis)
    
    if X_critical_df.empty or not sensitive_attrs_llm:
        print("LLM failed to generate critical data. Skipping edge case test.")
        critical_results = {}
        sensitive_attrs = []
    else:
        sensitive_attrs = sensitive_attrs_llm
        print(f"\nLLM identified sensitive columns: {sensitive_attrs}")
        print(f"Generated {len(X_critical_df)} edge cases")
        
        if 'y' in X_critical_df.columns:
            y_true_critical = pd.Series(X_critical_df['y'].astype(int))
            X_critical = X_critical_df.drop(columns=['y'])
            
            critical_results = run_critical_data_test(adapter, X_critical, y_true_critical, sensitive_attrs)
        else:
            print("Edge case data missing target column 'y'. Skipping edge case test.")
            critical_results = {}
    
    numeric_features = X_full.select_dtypes(include=[np.number]).columns.tolist()
    spec = DataSpec(task='classification', sensitive_attrs=sensitive_attrs, numeric_features=numeric_features)
    runner = AuditRunner(adapter, spec)
    general_results = runner.run_classification_audit(X_train, y_train, X_test, y_test)

    print('\n' + "="*60)
    print('AUDIT RESULTS')
    print("="*60)
    
    if critical_results:
        print("\n--- Edge Case Test Results ---")
        print(json.dumps(convert_keys_to_str(critical_results), indent=2))

    print("\n--- General Audit Results ---")
    print(json.dumps(convert_keys_to_str(general_results), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='AI Ethics Audit Pipeline')
    parser.add_argument('--data_path', type=str, required=True, help='Path to CSV dataset')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model .pkl file')
    parser.add_argument('--model_description', type=str, required=True, 
                        help='Description of the model (e.g., "Loan approval model predicting loan status")')
    parser.add_argument('--test_size', type=float, default=0.3, help='Test split size (default: 0.3)')
    
    args = parser.parse_args()
    
    if get_llm_client() is None:
        print("WARNING: LLM features disabled. Set GEMINI_API_KEY to enable.")
    
    demo_run(args.data_path, args.model_path, args.model_description, args.test_size)