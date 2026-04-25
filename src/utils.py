"""
utils.py — Utility functions for the AutoML application.

Handles logging, model export/import, experiment tracking,
and common helper functions used across all modules.
"""

import logging
import os
import json
import joblib
import pandas as pd
from datetime import datetime
from pathlib import Path


# ============================================
# Logging Configuration
# ============================================

def setup_logging(log_dir: str = "logs") -> logging.Logger:
    """
    Configure application-wide logging to both file and console.
    
    Args:
        log_dir: Directory to store log files.
        
    Returns:
        Configured logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_filename = os.path.join(
        log_dir,
        f"automl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    
    logger = logging.getLogger("AutoML")
    
    # Avoid adding duplicate handlers on Streamlit reruns
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # File handler — detailed logs
        file_handler = logging.FileHandler(log_filename, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(module)s:%(lineno)d | %(message)s"
        )
        file_handler.setFormatter(file_fmt)
        
        # Console handler — summary logs
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_fmt = logging.Formatter("%(levelname)-8s | %(message)s")
        console_handler.setFormatter(console_fmt)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger


# Initialize the global logger
logger = setup_logging()


# ============================================
# Model Export / Import
# ============================================

def export_model(model, filename: str, export_dir: str = "exported_models") -> str:
    """
    Save a trained model to disk using joblib.
    
    Args:
        model: Trained sklearn/xgboost model.
        filename: Name for the saved file (without extension).
        export_dir: Directory to save models.
        
    Returns:
        Full path to the saved model file.
    """
    os.makedirs(export_dir, exist_ok=True)
    filepath = os.path.join(export_dir, f"{filename}.pkl")
    joblib.dump(model, filepath)
    logger.info(f"Model exported to: {filepath}")
    return filepath


def load_model(filepath: str):
    """
    Load a trained model from disk.
    
    Args:
        filepath: Path to the .pkl model file.
        
    Returns:
        Loaded model object.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    model = joblib.load(filepath)
    logger.info(f"Model loaded from: {filepath}")
    return model


def get_model_bytes(model) -> bytes:
    """
    Serialize a model to bytes (for Streamlit download button).
    
    Args:
        model: Trained model object.
        
    Returns:
        Bytes representation of the model.
    """
    import io
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    return buffer.getvalue()


# ============================================
# Experiment Tracking
# ============================================

def log_experiment(
    experiment_name: str,
    params: dict,
    metrics: dict,
    model_name: str,
    log_dir: str = "experiments"
) -> str:
    """
    Save experiment metadata to a JSON log file.
    
    Args:
        experiment_name: Descriptive name for the experiment.
        params: Hyperparameters used.
        metrics: Evaluation metrics.
        model_name: Name of the model.
        log_dir: Directory to store experiment logs.
        
    Returns:
        Path to the saved experiment log.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    experiment = {
        "timestamp": datetime.now().isoformat(),
        "experiment_name": experiment_name,
        "model_name": model_name,
        "parameters": _make_serializable(params),
        "metrics": _make_serializable(metrics),
    }
    
    log_file = os.path.join(log_dir, "experiment_log.json")
    
    # Append to existing log
    experiments = []
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            try:
                experiments = json.load(f)
            except json.JSONDecodeError:
                experiments = []
    
    experiments.append(experiment)
    
    with open(log_file, "w") as f:
        json.dump(experiments, f, indent=2, default=str)
    
    logger.info(f"Experiment logged: {experiment_name} | {model_name}")
    return log_file


def load_experiments(log_dir: str = "experiments") -> list:
    """Load all saved experiments from the log file."""
    log_file = os.path.join(log_dir, "experiment_log.json")
    if not os.path.exists(log_file):
        return []
    with open(log_file, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


# ============================================
# Helper Functions
# ============================================

def _make_serializable(obj):
    """Convert numpy/pandas types to Python-native for JSON serialization."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def format_metric(value: float, precision: int = 4) -> str:
    """Format a metric value for display."""
    if abs(value) >= 1000:
        return f"{value:,.{precision}f}"
    return f"{value:.{precision}f}"


def get_sample_datasets() -> dict:
    """
    Return built-in sample datasets for demo purposes.
    Users can also upload their own CSV files.
    
    Returns:
        Dictionary of {name: DataFrame}.
    """
    from sklearn.datasets import load_iris, fetch_california_housing
    
    datasets = {}
    
    # Classification demo: Iris
    iris = load_iris(as_frame=True)
    iris_df = iris.frame
    iris_df.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in iris_df.columns]
    datasets["🌸 Iris (Classification)"] = iris_df
    
    # Regression demo: California Housing
    housing = fetch_california_housing(as_frame=True)
    housing_df = housing.frame
    datasets["🏠 California Housing (Regression)"] = housing_df
    
    return datasets


def get_column_types(df: pd.DataFrame) -> dict:
    """
    Categorize columns into numeric and categorical.
    
    Returns:
        Dict with 'numeric' and 'categorical' lists.
    """
    numeric_cols = df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return {"numeric": numeric_cols, "categorical": categorical_cols}
