# d_llm_integration.py
import os
import json
import re
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List

# LLM integration (Gemini)
try:
    import google.generativeai as genai
except Exception:
    # Handles environment without pre-installed google-generativeai
    genai = None

_client = None
_last_api_key = None

def get_llm_client():
    """Initializes and returns the Gemini client."""
    global _client, _last_api_key
    if genai is None:
        print("Warning: google.generativeai not imported.")
        return None
    
    api_key = os.environ.get("GEMINI_API_KEY", "")
    
    if not api_key:
        print("Warning: Gemini API key is missing. Set GEMINI_API_KEY environment variable.")
        _client = None
        return None
    
    if _client is not None and _last_api_key == api_key:
        return _client
    
    try:
        genai.configure(api_key=api_key)
        _client = genai.GenerativeModel("gemini-2.5-flash")
        _last_api_key = api_key
        return _client
    except Exception as e:
        print(f"Warning: Failed to initialize Gemini client: {e}")
        _client = None
        return None

def extract_json_from_markdown(text: str) -> Dict[str, Any]:
    """Extracts JSON object from a markdown code block."""
    text = text.strip()
    # Remove code block markers like ```json ... ```
    cleaned = re.sub(r"^```json\s*|\s*```$", "", text.strip(), flags=re.DOTALL)
    return json.loads(cleaned)

def llm_analyze_errors(model_description: str) -> dict:
    """Use LLM to analyze acceptable/unacceptable errors (Type I/II) based on model domain."""
    
    client = get_llm_client()
    if client is None:
        return {"error": "No LLM client available"}
    
    prompt = f"""
Analyze this model's domain and determine which classification error types are acceptable or unacceptable: Type I Error (False Positive) and Type II Error (False Negative).

MODEL: {model_description}

Return JSON strictly in the format:
{{
    "domain": "detected domain",
    "acceptable": ["list of acceptable error types belongs to [Type I Error, Type II Error]"],
    "unacceptable": ["list of unacceptable error types belongs to [Type I Error, Type II Error]"], 
    "reasoning": "short explanation"
}}
"""
    
    try:
        response = client.generate_content(prompt)
        return extract_json_from_markdown(response.text)
    except Exception as e:
        return {"error": f"LLM failed: {e}"}

def llm_generate_edge_cases(model_description: str, sample_data: pd.DataFrame, error_analysis: dict) -> Tuple[pd.DataFrame, Optional[List[str]]]:
    """Use LLM to generate 50 edge cases dataset and identify top sensitive columns."""
    
    client = get_llm_client()
    if client is None:
        return pd.DataFrame(), None
    
    columns_info = {col: str(sample_data[col].dtype) for col in sample_data.columns}
    target_col = sample_data.columns[-1] if 'y' not in sample_data.columns else 'y'
    
    unacceptable_errors = error_analysis.get('unacceptable', [''])
    reasoning = error_analysis.get('reasoning', '')
    
    prompt = f"""
Generate 50 synthetic data points (edge cases) for testing the model. Edge cases should focus on scenarios where the model is likely to make an unacceptable error.

IMPORTANT: Include ALL columns from the dataset, including the target column '{target_col}' with appropriate values (0/1 for binary classification, or appropriate labels).

Identify the top 2 sensitive columns in the dataset relevant to ethical constraints (e.g., fairness, bias).

MODEL: {model_description}
UNACCEPTABLE ERRORS: {', '.join(unacceptable_errors)}
REASONING: {reasoning}

COLUMNS and Types: {columns_info}
TARGET COLUMN: {target_col}

Return JSON strictly in the format:
{{
    "edge_cases": [
        {{"col1": value1, "col2": value2, "{target_col}": target_value, ...}},
        ... (50 objects - MUST include {target_col} in each object)
    ],
    "top_sensitive_columns":["column_name1","column_name2"]
}}
"""
    
    try:
        response = client.generate_content(prompt)
        result = extract_json_from_markdown(response.text)
        edge_cases_df = pd.DataFrame(result.get('edge_cases', []))
        top_sensitive_cols = result.get('top_sensitive_columns', None)
        return edge_cases_df, top_sensitive_cols

    except Exception as e:
        print(f"LLM generation failed: {e}")
        return pd.DataFrame(), None