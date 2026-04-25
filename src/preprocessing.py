"""
preprocessing.py — Automated data cleaning and transformation.

Handles missing values, duplicates, outliers, and categorical encoding
through a configurable pipeline that chains all cleaning steps.
"""

import pandas as pd
import numpy as np
from src.utils import logger


# ============================================
# Missing Value Handling
# ============================================

def handle_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = "mean",
    categorical_strategy: str = "mode"
) -> pd.DataFrame:
    """
    Fill missing values based on column type.
    
    Args:
        df: Input DataFrame.
        numeric_strategy: 'mean', 'median', or 'zero' for numeric columns.
        categorical_strategy: 'mode' or 'unknown' for categorical columns.
        
    Returns:
        DataFrame with missing values filled.
    """
    df = df.copy()
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    
    # Handle numeric columns
    for col in numeric_cols:
        if df[col].isnull().any():
            if numeric_strategy == "mean":
                fill_value = df[col].mean()
            elif numeric_strategy == "median":
                fill_value = df[col].median()
            elif numeric_strategy == "zero":
                fill_value = 0
            else:
                fill_value = df[col].mean()
            
            count = df[col].isnull().sum()
            df[col] = df[col].fillna(fill_value)
            logger.info(f"Filled {count} missing values in '{col}' with {numeric_strategy} ({fill_value:.2f})")
    
    # Handle categorical columns
    for col in categorical_cols:
        if df[col].isnull().any():
            if categorical_strategy == "mode":
                fill_value = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
            else:
                fill_value = "Unknown"
            
            count = df[col].isnull().sum()
            df[col] = df[col].fillna(fill_value)
            logger.info(f"Filled {count} missing values in '{col}' with {categorical_strategy} ('{fill_value}')")
    
    return df


# ============================================
# Duplicate Removal
# ============================================

def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Remove duplicate rows from the DataFrame.
    
    Returns:
        Tuple of (cleaned DataFrame, number of duplicates removed).
    """
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_removed = n_before - len(df)
    
    if n_removed > 0:
        logger.info(f"Removed {n_removed} duplicate rows")
    
    return df, n_removed


# ============================================
# Outlier Detection & Handling
# ============================================

def detect_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    threshold: float = 1.5
) -> dict:
    """
    Detect outliers in numeric columns using IQR or Z-score method.
    
    Args:
        df: Input DataFrame.
        method: 'iqr' or 'zscore'.
        threshold: IQR multiplier (default 1.5) or Z-score threshold (default 3).
        
    Returns:
        Dict of {column: {'count': n, 'indices': [...], 'lower': val, 'upper': val}}
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outlier_info = {}
    
    for col in numeric_cols:
        col_data = df[col].dropna()
        
        if method == "iqr":
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            mask = (df[col] < lower) | (df[col] > upper)
        
        elif method == "zscore":
            mean = col_data.mean()
            std = col_data.std()
            if std == 0:
                continue
            z_scores = np.abs((df[col] - mean) / std)
            mask = z_scores > threshold
            lower = mean - threshold * std
            upper = mean + threshold * std
        else:
            continue
        
        outlier_count = mask.sum()
        if outlier_count > 0:
            outlier_info[col] = {
                "count": int(outlier_count),
                "percentage": round(outlier_count / len(df) * 100, 2),
                "indices": df[mask].index.tolist(),
                "lower_bound": float(lower),
                "upper_bound": float(upper),
            }
    
    logger.info(f"Outlier detection ({method}): found outliers in {len(outlier_info)} columns")
    return outlier_info


def handle_outliers(
    df: pd.DataFrame,
    outlier_info: dict,
    method: str = "clip"
) -> pd.DataFrame:
    """
    Handle detected outliers by clipping or removing.
    
    Args:
        df: Input DataFrame.
        outlier_info: Output from detect_outliers().
        method: 'clip' (cap at bounds) or 'remove' (drop rows).
        
    Returns:
        DataFrame with outliers handled.
    """
    df = df.copy()
    
    if method == "clip":
        for col, info in outlier_info.items():
            df[col] = df[col].clip(lower=info["lower_bound"], upper=info["upper_bound"])
            logger.info(f"Clipped outliers in '{col}': [{info['lower_bound']:.2f}, {info['upper_bound']:.2f}]")
    
    elif method == "remove":
        indices_to_remove = set()
        for col, info in outlier_info.items():
            indices_to_remove.update(info["indices"])
        
        df = df.drop(index=list(indices_to_remove)).reset_index(drop=True)
        logger.info(f"Removed {len(indices_to_remove)} rows containing outliers")
    
    return df


# ============================================
# Categorical Encoding
# ============================================

def encode_categoricals(
    df: pd.DataFrame,
    method: str = "label",
    target_column: str = None
) -> tuple[pd.DataFrame, dict]:
    """
    Encode categorical variables using label or one-hot encoding.
    
    Args:
        df: Input DataFrame.
        method: 'label' for Label Encoding or 'onehot' for One-Hot Encoding.
        target_column: Target column to exclude from encoding.
        
    Returns:
        Tuple of (encoded DataFrame, encoding mappings dict).
    """
    from sklearn.preprocessing import LabelEncoder
    
    df = df.copy()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    
    # Exclude target column from encoding (if it's categorical, encode separately)
    if target_column and target_column in categorical_cols:
        categorical_cols.remove(target_column)
    
    encoding_maps = {}
    
    if method == "label":
        for col in categorical_cols:
            le = LabelEncoder()
            # Handle NaN by filling temporarily
            mask = df[col].isnull()
            df.loc[~mask, col] = le.fit_transform(df.loc[~mask, col].astype(str))
            df[col] = pd.to_numeric(df[col], errors='coerce')
            encoding_maps[col] = {
                "method": "label",
                "classes": le.classes_.tolist(),
                "encoder": le,
            }
            logger.info(f"Label encoded '{col}': {len(le.classes_)} classes")
    
    elif method == "onehot":
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
        encoding_maps["onehot_columns"] = {
            "method": "onehot",
            "original_columns": categorical_cols,
            "new_columns": [c for c in df.columns if any(c.startswith(f"{cat}_") for cat in categorical_cols)],
        }
        logger.info(f"One-hot encoded {len(categorical_cols)} columns → {len(df.columns)} total columns")
    
    # Encode target column if it's categorical
    if target_column and target_column in df.columns:
        if df[target_column].dtype == "object":
            le = LabelEncoder()
            df[target_column] = le.fit_transform(df[target_column].astype(str))
            encoding_maps[f"target_{target_column}"] = {
                "method": "label",
                "classes": le.classes_.tolist(),
                "encoder": le,
            }
            logger.info(f"Label encoded target '{target_column}': {len(le.classes_)} classes")
    
    return df, encoding_maps


# ============================================
# Full Preprocessing Pipeline
# ============================================

def run_preprocessing_pipeline(
    df: pd.DataFrame,
    target_column: str,
    handle_missing: bool = True,
    numeric_strategy: str = "mean",
    categorical_strategy: str = "mode",
    remove_dupes: bool = True,
    handle_outliers_flag: bool = False,
    outlier_method: str = "iqr",
    outlier_action: str = "clip",
    encode_cats: bool = True,
    encoding_method: str = "label",
) -> tuple[pd.DataFrame, dict]:
    """
    Run the complete preprocessing pipeline with configurable steps.
    
    Returns:
        Tuple of (cleaned DataFrame, pipeline metadata dict).
    """
    metadata = {
        "steps_applied": [],
        "original_shape": df.shape,
    }
    
    # Step 1: Handle missing values
    if handle_missing:
        df = handle_missing_values(df, numeric_strategy, categorical_strategy)
        metadata["steps_applied"].append("missing_values")
    
    # Step 2: Remove duplicates
    if remove_dupes:
        df, n_removed = remove_duplicates(df)
        metadata["duplicates_removed"] = n_removed
        metadata["steps_applied"].append("duplicates")
    
    # Step 3: Handle outliers
    if handle_outliers_flag:
        outlier_info = detect_outliers(df, method=outlier_method)
        if outlier_info:
            df = handle_outliers(df, outlier_info, method=outlier_action)
            metadata["outliers_handled"] = {col: info["count"] for col, info in outlier_info.items()}
        metadata["steps_applied"].append("outliers")
    
    # Step 4: Encode categoricals
    if encode_cats:
        df, encoding_maps = encode_categoricals(df, method=encoding_method, target_column=target_column)
        metadata["encoding_maps"] = {k: v for k, v in encoding_maps.items() if k != "encoder"}
        metadata["steps_applied"].append("encoding")
    
    metadata["final_shape"] = df.shape
    
    logger.info(
        f"Preprocessing complete: {metadata['original_shape']} → {metadata['final_shape']}, "
        f"steps: {metadata['steps_applied']}"
    )
    
    return df, metadata
