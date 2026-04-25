"""
evaluation.py — Model evaluation and comparison.

Computes classification and regression metrics, builds comparison
tables, and identifies the best-performing model.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report,
)
from src.utils import logger


# ============================================
# Classification Metrics
# ============================================

def evaluate_classification(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> dict:
    """
    Evaluate a classification model with standard metrics.
    
    Returns:
        Dict with Accuracy, Precision, Recall, F1-Score.
    """
    y_pred = model.predict(X_test)
    
    # Determine averaging method based on number of classes
    n_classes = len(np.unique(y_test))
    average = "binary" if n_classes == 2 else "weighted"
    
    metrics = {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average=average, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, average=average, zero_division=0), 4),
        "F1-Score": round(f1_score(y_test, y_pred, average=average, zero_division=0), 4),
    }
    
    logger.info(
        f"Classification eval [{model_name}]: "
        f"Acc={metrics['Accuracy']}, F1={metrics['F1-Score']}"
    )
    
    return metrics


def get_confusion_matrix(model, X_test: pd.DataFrame, y_test: pd.Series) -> np.ndarray:
    """Compute confusion matrix for a classification model."""
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)


def get_classification_report(model, X_test: pd.DataFrame, y_test: pd.Series) -> str:
    """Get detailed classification report."""
    y_pred = model.predict(X_test)
    return classification_report(y_test, y_pred, zero_division=0)


# ============================================
# Regression Metrics
# ============================================

def evaluate_regression(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> dict:
    """
    Evaluate a regression model with standard metrics.
    
    Returns:
        Dict with RMSE, MAE, R² Score.
    """
    y_pred = model.predict(X_test)
    
    metrics = {
        "Model": model_name,
        "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "MAE": round(mean_absolute_error(y_test, y_pred), 4),
        "R² Score": round(r2_score(y_test, y_pred), 4),
    }
    
    logger.info(
        f"Regression eval [{model_name}]: "
        f"RMSE={metrics['RMSE']}, R²={metrics['R² Score']}"
    )
    
    return metrics


# ============================================
# Model Comparison
# ============================================

def compare_models(
    trained_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    problem_type: str,
) -> pd.DataFrame:
    """
    Evaluate all trained models and create a comparison table.
    
    Args:
        trained_models: Dict of {model_name: trained_model}.
        X_test: Test features.
        y_test: Test target.
        problem_type: 'classification' or 'regression'.
        
    Returns:
        DataFrame with all models and their metrics, sorted by best performance.
    """
    results = []
    
    for name, model in trained_models.items():
        try:
            if problem_type == "classification":
                metrics = evaluate_classification(model, X_test, y_test, name)
            else:
                metrics = evaluate_regression(model, X_test, y_test, name)
            results.append(metrics)
        except Exception as e:
            logger.error(f"Evaluation failed for {name}: {str(e)}")
    
    if not results:
        return pd.DataFrame()
    
    comparison_df = pd.DataFrame(results)
    
    # Sort by best metric
    if problem_type == "classification":
        comparison_df = comparison_df.sort_values("F1-Score", ascending=False)
    else:
        comparison_df = comparison_df.sort_values("R² Score", ascending=False)
    
    comparison_df = comparison_df.reset_index(drop=True)
    
    logger.info(f"Model comparison complete: {len(results)} models evaluated")
    return comparison_df


def get_best_model(
    trained_models: dict,
    comparison_df: pd.DataFrame,
    problem_type: str,
) -> tuple:
    """
    Identify the best-performing model.
    
    Returns:
        Tuple of (model_name, model_instance, metrics_dict).
    """
    if comparison_df.empty:
        return None, None, {}
    
    best_row = comparison_df.iloc[0]
    best_name = best_row["Model"]
    best_model = trained_models[best_name]
    best_metrics = best_row.to_dict()
    
    logger.info(f"Best model: {best_name}")
    return best_name, best_model, best_metrics


def get_predictions(model, X: pd.DataFrame) -> np.ndarray:
    """Get predictions from a trained model."""
    return model.predict(X)
