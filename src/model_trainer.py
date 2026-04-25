"""
model_trainer.py — Model training pipeline.

Provides classification and regression model factories,
trains all models with progress tracking, and handles cross-validation.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingRegressor,
)
from xgboost import XGBClassifier
from src.utils import logger


# ============================================
# Model Factories
# ============================================

def get_classification_models() -> dict:
    """
    Return a dictionary of classification models with default hyperparameters.
    
    Returns:
        Dict of {model_name: model_instance}.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=10,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            random_state=42,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        ),
    }
    
    logger.info(f"Classification models initialized: {list(models.keys())}")
    return models


def get_regression_models() -> dict:
    """
    Return a dictionary of regression models with default hyperparameters.
    
    Returns:
        Dict of {model_name: model_instance}.
    """
    models = {
        "Linear Regression": LinearRegression(n_jobs=-1),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42,
            max_depth=10,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            random_state=42,
        ),
    }
    
    logger.info(f"Regression models initialized: {list(models.keys())}")
    return models


# ============================================
# Data Splitting
# ============================================

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
    problem_type: str = "classification",
) -> tuple:
    """
    Split data into train and test sets.
    
    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Fraction for test set.
        random_state: Random seed.
        stratify: Whether to stratify (classification only).
        problem_type: 'classification' or 'regression'.
        
    Returns:
        (X_train, X_test, y_train, y_test)
    """
    stratify_col = y if (stratify and problem_type == "classification") else None
    
    # Check if stratification is possible (need enough samples per class)
    if stratify_col is not None:
        min_class_count = y.value_counts().min()
        if min_class_count < 2:
            stratify_col = None
            logger.warning("Stratification disabled: some classes have < 2 samples")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    
    logger.info(
        f"Data split: train={len(X_train)}, test={len(X_test)} "
        f"(test_size={test_size}, stratify={stratify_col is not None})"
    )
    
    return X_train, X_test, y_train, y_test


# ============================================
# Training Pipeline
# ============================================

def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    problem_type: str,
    progress_callback=None,
) -> dict:
    """
    Train all models for the given problem type.
    
    Args:
        X_train: Training features.
        y_train: Training target.
        problem_type: 'classification' or 'regression'.
        progress_callback: Optional callable(model_name, idx, total) for progress tracking.
        
    Returns:
        Dict of {model_name: trained_model}.
    """
    if problem_type == "classification":
        models = get_classification_models()
    else:
        models = get_regression_models()
    
    trained_models = {}
    total = len(models)
    
    for idx, (name, model) in enumerate(models.items()):
        try:
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            trained_models[name] = model
            logger.info(f"✓ {name} trained successfully")
            
            if progress_callback:
                progress_callback(name, idx + 1, total)
        
        except Exception as e:
            logger.error(f"✗ Failed to train {name}: {str(e)}")
            if progress_callback:
                progress_callback(f"✗ {name} (failed)", idx + 1, total)
    
    return trained_models


def cross_validate_models(
    X: pd.DataFrame,
    y: pd.Series,
    problem_type: str,
    cv: int = 5,
) -> pd.DataFrame:
    """
    Perform K-fold cross-validation for all models.
    
    Returns:
        DataFrame with model names and cross-validation scores.
    """
    if problem_type == "classification":
        models = get_classification_models()
        scoring = "accuracy"
    else:
        models = get_regression_models()
        scoring = "r2"
    
    results = []
    
    for name, model in models.items():
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            results.append({
                "Model": name,
                "Mean_Score": scores.mean(),
                "Std_Score": scores.std(),
                "Min_Score": scores.min(),
                "Max_Score": scores.max(),
            })
            logger.info(f"CV {name}: {scores.mean():.4f} ± {scores.std():.4f}")
        except Exception as e:
            logger.error(f"CV failed for {name}: {str(e)}")
    
    return pd.DataFrame(results).sort_values("Mean_Score", ascending=False).reset_index(drop=True)
