"""
feature_engineering.py — Feature selection and scaling.

Provides correlation-based and importance-based feature selection,
along with feature normalization/standardization.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from src.utils import logger


# ============================================
# Feature Selection — Correlation Based
# ============================================

def select_features_correlation(
    df: pd.DataFrame,
    target_column: str,
    threshold: float = 0.05,
    max_features: int = None
) -> tuple[list, pd.DataFrame]:
    """
    Select features based on absolute correlation with the target.
    
    Args:
        df: Input DataFrame (numeric columns only).
        target_column: Name of the target column.
        threshold: Minimum absolute correlation to keep a feature.
        max_features: Maximum number of features to keep.
        
    Returns:
        Tuple of (selected feature names, correlation DataFrame).
    """
    # Only use numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    
    if target_column not in numeric_df.columns:
        logger.warning(f"Target '{target_column}' not numeric, skipping correlation selection.")
        return numeric_df.columns.drop(target_column, errors="ignore").tolist(), pd.DataFrame()
    
    # Compute correlations with target
    correlations = numeric_df.corr()[target_column].drop(target_column, errors="ignore")
    abs_correlations = correlations.abs().sort_values(ascending=False)
    
    # Filter by threshold
    selected = abs_correlations[abs_correlations >= threshold].index.tolist()
    
    # Limit number of features if specified
    if max_features and len(selected) > max_features:
        selected = selected[:max_features]
    
    # Build correlation info DataFrame
    corr_df = pd.DataFrame({
        "Feature": abs_correlations.index,
        "Correlation": correlations.values,
        "Abs_Correlation": abs_correlations.values,
        "Selected": [f in selected for f in abs_correlations.index],
    })
    
    logger.info(
        f"Correlation selection: {len(selected)}/{len(abs_correlations)} features "
        f"(threshold={threshold})"
    )
    
    return selected, corr_df


# ============================================
# Feature Selection — Importance Based
# ============================================

def select_features_importance(
    X: pd.DataFrame,
    y: pd.Series,
    problem_type: str = "classification",
    top_k: int = None,
    threshold: float = 0.01
) -> tuple[list, pd.DataFrame]:
    """
    Select features based on tree-based feature importance.
    
    Uses a quick Random Forest to estimate feature importances.
    
    Args:
        X: Feature matrix.
        y: Target vector.
        problem_type: 'classification' or 'regression'.
        top_k: Number of top features to keep (None = use threshold).
        threshold: Minimum importance to keep a feature.
        
    Returns:
        Tuple of (selected feature names, importance DataFrame).
    """
    # Train a quick Random Forest for importances
    if problem_type == "classification":
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    # Ensure X is numeric
    X_numeric = X.select_dtypes(include=[np.number])
    
    # Handle any remaining NaN
    X_clean = X_numeric.fillna(X_numeric.median())
    
    model.fit(X_clean, y)
    importances = model.feature_importances_
    
    # Build importance DataFrame
    importance_df = pd.DataFrame({
        "Feature": X_clean.columns,
        "Importance": importances,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    
    # Select features
    if top_k:
        selected = importance_df.head(top_k)["Feature"].tolist()
    else:
        selected = importance_df[importance_df["Importance"] >= threshold]["Feature"].tolist()
    
    importance_df["Selected"] = importance_df["Feature"].isin(selected)
    
    logger.info(
        f"Importance selection: {len(selected)}/{len(X_clean.columns)} features "
        f"(top_k={top_k}, threshold={threshold})"
    )
    
    return selected, importance_df


# ============================================
# Feature Scaling
# ============================================

def scale_features(
    df: pd.DataFrame,
    columns: list = None,
    method: str = "standard",
    target_column: str = None,
) -> tuple[pd.DataFrame, object]:
    """
    Scale numeric features using StandardScaler or MinMaxScaler.
    
    Args:
        df: Input DataFrame.
        columns: Specific columns to scale (None = all numeric).
        method: 'standard' (z-score) or 'minmax' (0-1 range).
        target_column: Target column to exclude from scaling.
        
    Returns:
        Tuple of (scaled DataFrame, fitted scaler object).
    """
    df = df.copy()
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Don't scale the target
    if target_column and target_column in columns:
        columns.remove(target_column)
    
    if not columns:
        logger.info("No columns to scale.")
        return df, None
    
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    df[columns] = scaler.fit_transform(df[columns])
    
    logger.info(f"Scaled {len(columns)} columns using {method} scaler")
    
    return df, scaler


# ============================================
# Prepare Final Dataset
# ============================================

def prepare_features(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    selection_method: str = "importance",
    correlation_threshold: float = 0.05,
    top_k_features: int = None,
    scale_method: str = None,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Full feature preparation pipeline: select + scale.
    
    Returns:
        Tuple of (X DataFrame, y Series, metadata dict).
    """
    metadata = {}
    
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Ensure all features are numeric
    X = X.select_dtypes(include=[np.number])
    
    # Feature selection
    if selection_method == "correlation":
        selected, corr_df = select_features_correlation(
            df, target_column, threshold=correlation_threshold, max_features=top_k_features
        )
        metadata["correlation_info"] = corr_df
        X = X[selected] if selected else X
    
    elif selection_method == "importance":
        selected, importance_df = select_features_importance(
            X, y, problem_type, top_k=top_k_features
        )
        metadata["importance_info"] = importance_df
        X = X[selected] if selected else X
    
    metadata["selected_features"] = X.columns.tolist()
    metadata["n_features"] = len(X.columns)
    
    # Feature scaling
    scaler = None
    if scale_method and scale_method != "none":
        X, scaler = scale_features(X, method=scale_method)
        metadata["scaler"] = scaler
        metadata["scale_method"] = scale_method
    
    logger.info(
        f"Features prepared: {metadata['n_features']} features, "
        f"selection={selection_method}, scaling={scale_method}"
    )
    
    return X, y, metadata
