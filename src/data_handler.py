"""
data_handler.py — Data loading, preview, and problem type detection.

Handles CSV file ingestion, dataset statistics, and automatic
classification vs regression detection based on target column analysis.
"""

import pandas as pd
import numpy as np
import streamlit as st
from src.utils import logger


# ============================================
# Data Loading
# ============================================

@st.cache_data(show_spinner=False)
def load_dataset(file) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame with error handling.
    
    Args:
        file: Uploaded file object from Streamlit file_uploader.
        
    Returns:
        Loaded DataFrame.
        
    Raises:
        ValueError: If the file cannot be parsed as CSV.
    """
    try:
        df = pd.read_csv(file)
        
        if df.empty:
            raise ValueError("The uploaded file is empty.")
        if len(df.columns) < 2:
            raise ValueError("Dataset must have at least 2 columns.")
        
        logger.info(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
        return df
    
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file is empty or contains no valid data.")
    except pd.errors.ParserError:
        raise ValueError("Could not parse the file. Please ensure it is a valid CSV.")
    except Exception as e:
        raise ValueError(f"Error loading dataset: {str(e)}")


# ============================================
# Dataset Preview & Info
# ============================================

def get_preview(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the first N rows of the dataset."""
    return df.head(n)


def get_dataset_info(df: pd.DataFrame) -> dict:
    """
    Compute comprehensive dataset statistics.
    
    Returns:
        Dictionary containing:
        - shape: (rows, columns)
        - columns: list of column names
        - dtypes: dict of {column: dtype}
        - missing_values: dict of {column: count}
        - missing_pct: dict of {column: percentage}
        - duplicates: number of duplicate rows
        - memory_usage: total memory in MB
        - numeric_columns: list of numeric column names
        - categorical_columns: list of categorical column names
        - numeric_stats: descriptive statistics for numeric columns
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    info = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing.to_dict(),
        "missing_pct": missing_pct.to_dict(),
        "total_missing": int(missing.sum()),
        "duplicates": int(df.duplicated().sum()),
        "memory_usage": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_stats": df[numeric_cols].describe().to_dict() if numeric_cols else {},
    }
    
    logger.info(
        f"Dataset info: {info['shape'][0]} rows, {info['shape'][1]} cols, "
        f"{info['total_missing']} missing, {info['duplicates']} duplicates"
    )
    
    return info


# ============================================
# Problem Type Detection
# ============================================

def detect_problem_type(df: pd.DataFrame, target_column: str) -> str:
    """
    Automatically detect whether the ML task is classification or regression.
    
    Heuristic:
    - If the target is object/category type → Classification
    - If the target is boolean → Classification
    - If the target has ≤ 20 unique values AND is integer → Classification  
    - Otherwise → Regression
    
    Args:
        df: Input DataFrame.
        target_column: Name of the target column.
        
    Returns:
        "classification" or "regression"
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    
    target = df[target_column]
    n_unique = target.nunique()
    dtype = target.dtype
    
    # Object or category → always classification
    if dtype == "object" or dtype.name == "category":
        problem_type = "classification"
    # Boolean → classification
    elif dtype == "bool":
        problem_type = "classification"
    # Integer with few unique values → classification
    elif np.issubdtype(dtype, np.integer) and n_unique <= 20:
        problem_type = "classification"
    # Float with very few unique values → might be classification
    elif np.issubdtype(dtype, np.floating) and n_unique <= 10:
        problem_type = "classification"
    # Otherwise → regression
    else:
        problem_type = "regression"
    
    logger.info(
        f"Problem type detected: {problem_type} "
        f"(target='{target_column}', dtype={dtype}, unique={n_unique})"
    )
    
    return problem_type


def get_target_summary(df: pd.DataFrame, target_column: str) -> dict:
    """
    Get summary statistics for the target column.
    
    Returns:
        Dict with target distribution info.
    """
    target = df[target_column]
    summary = {
        "name": target_column,
        "dtype": str(target.dtype),
        "unique_values": int(target.nunique()),
        "missing": int(target.isnull().sum()),
    }
    
    if target.dtype == "object" or target.nunique() <= 20:
        summary["value_counts"] = target.value_counts().to_dict()
    else:
        summary["mean"] = float(target.mean())
        summary["median"] = float(target.median())
        summary["std"] = float(target.std())
        summary["min"] = float(target.min())
        summary["max"] = float(target.max())
    
    return summary
