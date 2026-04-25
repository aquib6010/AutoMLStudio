"""
database.py — SQLite database integration for experiment tracking.

Provides persistent storage for datasets, experiments, predictions,
and pipeline configurations using SQL — demonstrating database skills.
"""

import sqlite3
import json
import os
import pandas as pd
import numpy as np
from datetime import datetime
from src.utils import logger


# ============================================
# Database Connection Manager
# ============================================

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "automl_studio.db")


def get_connection() -> sqlite3.Connection:
    """Get a SQLite database connection with row factory."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # Better concurrent read performance
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_database():
    """
    Initialize the database schema.
    Creates all tables if they don't exist.
    
    Schema Design:
    - experiments: Stores ML experiment metadata and results
    - predictions: Logs individual predictions with inputs/outputs
    - datasets: Tracks uploaded datasets and their metadata
    - pipeline_configs: Saves reproducible pipeline configurations
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    # ---- Experiments Table ----
    # Tracks every model training run with parameters and metrics
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_name TEXT NOT NULL,
            model_name TEXT NOT NULL,
            problem_type TEXT CHECK(problem_type IN ('classification', 'regression')),
            dataset_name TEXT,
            parameters TEXT,           -- JSON string of hyperparameters
            metrics TEXT,              -- JSON string of evaluation metrics
            feature_count INTEGER,
            train_size INTEGER,
            test_size INTEGER,
            best_score REAL,
            is_tuned BOOLEAN DEFAULT 0,
            duration_seconds REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # ---- Predictions Table ----
    # Logs every prediction made through the UI
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id INTEGER,
            model_name TEXT NOT NULL,
            input_features TEXT NOT NULL,  -- JSON string of feature values
            prediction_value TEXT NOT NULL,
            confidence REAL,
            problem_type TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (experiment_id) REFERENCES experiments(id)
        )
    """)
    
    # ---- Datasets Table ----
    # Metadata about uploaded datasets
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            file_name TEXT,
            row_count INTEGER,
            column_count INTEGER,
            target_column TEXT,
            problem_type TEXT,
            missing_values INTEGER,
            duplicate_rows INTEGER,
            memory_mb REAL,
            column_types TEXT,         -- JSON: {col: dtype}
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # ---- Pipeline Configs Table ----
    # Reproducible pipeline configurations
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_configs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            config_name TEXT NOT NULL,
            dataset_id INTEGER,
            preprocessing_config TEXT,   -- JSON: cleaning parameters
            feature_config TEXT,         -- JSON: feature engineering params
            model_config TEXT,           -- JSON: model selection & params
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (dataset_id) REFERENCES datasets(id)
        )
    """)
    
    # ---- Create Indexes for Fast Queries ----
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_experiments_model 
        ON experiments(model_name)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_experiments_date 
        ON experiments(created_at)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_predictions_date 
        ON predictions(created_at)
    """)
    
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully")


# ============================================
# Experiment Operations (CRUD)
# ============================================

def save_experiment(
    experiment_name: str,
    model_name: str,
    problem_type: str,
    parameters: dict,
    metrics: dict,
    dataset_name: str = None,
    feature_count: int = 0,
    train_size: int = 0,
    test_size: int = 0,
    best_score: float = 0.0,
    is_tuned: bool = False,
    duration_seconds: float = 0.0,
) -> int:
    """
    Save an experiment to the database.
    
    Returns:
        The ID of the inserted experiment.
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO experiments 
        (experiment_name, model_name, problem_type, dataset_name,
         parameters, metrics, feature_count, train_size, test_size,
         best_score, is_tuned, duration_seconds)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        experiment_name, model_name, problem_type, dataset_name,
        json.dumps(parameters, default=str),
        json.dumps(metrics, default=str),
        feature_count, train_size, test_size,
        best_score, is_tuned, duration_seconds,
    ))
    
    experiment_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    logger.info(f"Experiment saved to DB: {model_name} (id={experiment_id})")
    return experiment_id


def get_all_experiments() -> pd.DataFrame:
    """
    Retrieve all experiments as a DataFrame.
    
    SQL Query: SELECT with ORDER BY for latest-first display.
    """
    conn = get_connection()
    
    df = pd.read_sql_query("""
        SELECT 
            id,
            experiment_name,
            model_name,
            problem_type,
            dataset_name,
            best_score,
            is_tuned,
            feature_count,
            train_size,
            test_size,
            duration_seconds,
            metrics,
            parameters,
            created_at
        FROM experiments
        ORDER BY created_at DESC
    """, conn)
    
    conn.close()
    return df


def get_best_experiments(problem_type: str = None, top_n: int = 5) -> pd.DataFrame:
    """
    Get the top N best-performing experiments.
    
    Uses conditional SQL to filter by problem type.
    """
    conn = get_connection()
    
    query = """
        SELECT 
            model_name,
            best_score,
            is_tuned,
            feature_count,
            metrics,
            created_at
        FROM experiments
    """
    params = []
    
    if problem_type:
        query += " WHERE problem_type = ?"
        params.append(problem_type)
    
    query += " ORDER BY best_score DESC LIMIT ?"
    params.append(top_n)
    
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


def get_experiment_stats() -> dict:
    """
    Get aggregate statistics across all experiments.
    
    Demonstrates SQL aggregation functions: COUNT, AVG, MAX, MIN, GROUP BY.
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    # Total experiments
    cursor.execute("SELECT COUNT(*) as total FROM experiments")
    total = cursor.fetchone()["total"]
    
    # Average score by model
    cursor.execute("""
        SELECT 
            model_name,
            COUNT(*) as runs,
            ROUND(AVG(best_score), 4) as avg_score,
            ROUND(MAX(best_score), 4) as best_score,
            ROUND(MIN(best_score), 4) as worst_score
        FROM experiments
        GROUP BY model_name
        ORDER BY avg_score DESC
    """)
    model_stats = [dict(row) for row in cursor.fetchall()]
    
    # Experiments per problem type
    cursor.execute("""
        SELECT 
            problem_type,
            COUNT(*) as count
        FROM experiments
        GROUP BY problem_type
    """)
    type_counts = {row["problem_type"]: row["count"] for row in cursor.fetchall()}
    
    # Recent experiments
    cursor.execute("""
        SELECT model_name, best_score, created_at
        FROM experiments
        ORDER BY created_at DESC
        LIMIT 5
    """)
    recent = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    
    return {
        "total_experiments": total,
        "model_stats": model_stats,
        "type_counts": type_counts,
        "recent": recent,
    }


# ============================================
# Prediction Logging
# ============================================

def save_prediction(
    model_name: str,
    input_features: dict,
    prediction_value: str,
    confidence: float = None,
    problem_type: str = None,
    experiment_id: int = None,
) -> int:
    """Save a prediction to the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO predictions 
        (experiment_id, model_name, input_features, prediction_value, 
         confidence, problem_type)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        experiment_id, model_name,
        json.dumps(input_features, default=str),
        str(prediction_value),
        confidence, problem_type,
    ))
    
    pred_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    logger.info(f"Prediction saved to DB: {prediction_value} (id={pred_id})")
    return pred_id


def get_all_predictions() -> pd.DataFrame:
    """Retrieve all predictions with a JOIN to experiments."""
    conn = get_connection()
    
    df = pd.read_sql_query("""
        SELECT 
            p.id,
            p.model_name,
            p.prediction_value,
            p.confidence,
            p.problem_type,
            p.input_features,
            p.created_at,
            e.experiment_name
        FROM predictions p
        LEFT JOIN experiments e ON p.experiment_id = e.id
        ORDER BY p.created_at DESC
    """, conn)
    
    conn.close()
    return df


def get_prediction_stats() -> dict:
    """Get prediction statistics using SQL aggregation."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) as total FROM predictions")
    total = cursor.fetchone()["total"]
    
    cursor.execute("""
        SELECT 
            model_name,
            COUNT(*) as prediction_count,
            ROUND(AVG(confidence), 4) as avg_confidence
        FROM predictions
        WHERE confidence IS NOT NULL
        GROUP BY model_name
        ORDER BY prediction_count DESC
    """)
    by_model = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    return {"total_predictions": total, "by_model": by_model}


# ============================================
# Dataset Tracking
# ============================================

def save_dataset_info(
    name: str,
    file_name: str,
    row_count: int,
    column_count: int,
    target_column: str,
    problem_type: str,
    missing_values: int,
    duplicate_rows: int,
    memory_mb: float,
    column_types: dict,
) -> int:
    """Save dataset metadata to the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO datasets
        (name, file_name, row_count, column_count, target_column,
         problem_type, missing_values, duplicate_rows, memory_mb, column_types)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        name, file_name, row_count, column_count, target_column,
        problem_type, missing_values, duplicate_rows, memory_mb,
        json.dumps(column_types, default=str),
    ))
    
    dataset_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return dataset_id


def get_all_datasets() -> pd.DataFrame:
    """Retrieve all tracked datasets."""
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT id, name, file_name, row_count, column_count,
               target_column, problem_type, missing_values, 
               duplicate_rows, memory_mb, uploaded_at
        FROM datasets
        ORDER BY uploaded_at DESC
    """, conn)
    conn.close()
    return df


# ============================================
# Pipeline Configuration (Reproducibility)
# ============================================

def save_pipeline_config(
    config_name: str,
    preprocessing_config: dict,
    feature_config: dict,
    model_config: dict,
    dataset_id: int = None,
    notes: str = "",
) -> int:
    """
    Save a complete pipeline configuration for reproducibility.
    
    Allows users to reload exact preprocessing + model settings later.
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO pipeline_configs
        (config_name, dataset_id, preprocessing_config, 
         feature_config, model_config, notes)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        config_name, dataset_id,
        json.dumps(preprocessing_config, default=str),
        json.dumps(feature_config, default=str),
        json.dumps(model_config, default=str),
        notes,
    ))
    
    config_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    logger.info(f"Pipeline config saved: {config_name} (id={config_id})")
    return config_id


def get_all_pipeline_configs() -> pd.DataFrame:
    """Retrieve all saved pipeline configurations."""
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT 
            pc.id,
            pc.config_name,
            pc.notes,
            pc.created_at,
            d.name as dataset_name
        FROM pipeline_configs pc
        LEFT JOIN datasets d ON pc.dataset_id = d.id
        ORDER BY pc.created_at DESC
    """, conn)
    conn.close()
    return df


def get_pipeline_config(config_id: int) -> dict:
    """Load a specific pipeline configuration by ID."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT * FROM pipeline_configs WHERE id = ?
    """, (config_id,))
    
    row = cursor.fetchone()
    conn.close()
    
    if row is None:
        return {}
    
    return {
        "id": row["id"],
        "config_name": row["config_name"],
        "preprocessing_config": json.loads(row["preprocessing_config"]),
        "feature_config": json.loads(row["feature_config"]),
        "model_config": json.loads(row["model_config"]),
        "notes": row["notes"],
        "created_at": row["created_at"],
    }


# ============================================
# SQL Query Interface (for advanced users)
# ============================================

def run_custom_query(query: str) -> pd.DataFrame:
    """
    Execute a read-only SQL query and return results as DataFrame.
    Only SELECT queries are allowed for safety.
    """
    query_stripped = query.strip().upper()
    if not query_stripped.startswith("SELECT"):
        raise ValueError("Only SELECT queries are allowed.")
    
    conn = get_connection()
    try:
        df = pd.read_sql_query(query, conn)
    except Exception as e:
        conn.close()
        raise ValueError(f"SQL Error: {str(e)}")
    
    conn.close()
    return df


# ============================================
# Initialize on import
# ============================================

init_database()
