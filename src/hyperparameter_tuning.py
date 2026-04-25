"""
hyperparameter_tuning.py — Automated hyperparameter optimization.

Implements GridSearch and RandomizedSearch for the top-performing models,
with predefined parameter grids for each model type.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from src.utils import logger


# ============================================
# Parameter Grids
# ============================================

def get_param_grid(model_name: str) -> dict:
    """
    Return a predefined hyperparameter search space for the given model.
    
    Args:
        model_name: Name of the model (must match model_trainer names).
        
    Returns:
        Dictionary of parameter distributions/grids.
    """
    grids = {
        # Classification models
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10, 100],
            "penalty": ["l2"],
            "solver": ["lbfgs", "saga"],
            "max_iter": [1000],
        },
        "Decision Tree": {
            "max_depth": [3, 5, 7, 10, 15, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "criterion": ["gini", "entropy"],
        },
        "Random Forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", "log2"],
        },
        "XGBoost": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        },
        # Regression models
        "Linear Regression": {},  # No hyperparameters to tune
        "Gradient Boosting": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "min_samples_split": [2, 5, 10],
        },
    }
    
    return grids.get(model_name, {})


# ============================================
# Hyperparameter Tuning
# ============================================

def tune_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    param_grid: dict,
    method: str = "random",
    cv: int = 5,
    n_iter: int = 20,
    scoring: str = None,
    problem_type: str = "classification",
) -> tuple:
    """
    Perform hyperparameter tuning on a single model.
    
    Args:
        model: Model instance to tune.
        X: Training features.
        y: Training target.
        param_grid: Hyperparameter search space.
        method: 'grid' for GridSearchCV, 'random' for RandomizedSearchCV.
        cv: Number of cross-validation folds.
        n_iter: Number of iterations for RandomizedSearch.
        scoring: Scoring metric (none = auto-select).
        problem_type: 'classification' or 'regression'.
        
    Returns:
        Tuple of (best_model, best_params, best_score, cv_results_df).
    """
    if not param_grid:
        logger.info("No parameters to tune — returning original model.")
        return model, {}, 0.0, pd.DataFrame()
    
    # Auto-select scoring metric
    if scoring is None:
        scoring = "f1_weighted" if problem_type == "classification" else "r2"
    
    logger.info(f"Tuning with {method} search ({n_iter} iter, {cv}-fold CV, scoring={scoring})")
    
    try:
        if method == "grid":
            searcher = GridSearchCV(
                model, param_grid,
                cv=cv, scoring=scoring,
                n_jobs=-1, verbose=0,
                return_train_score=True,
            )
        else:
            # For RandomizedSearch, calculate reasonable n_iter
            total_combinations = 1
            for v in param_grid.values():
                total_combinations *= len(v) if isinstance(v, list) else 1
            actual_iter = min(n_iter, total_combinations)
            
            searcher = RandomizedSearchCV(
                model, param_grid,
                n_iter=actual_iter,
                cv=cv, scoring=scoring,
                n_jobs=-1, verbose=0,
                random_state=42,
                return_train_score=True,
            )
        
        searcher.fit(X, y)
        
        best_model = searcher.best_estimator_
        best_params = searcher.best_params_
        best_score = searcher.best_score_
        
        # Build results DataFrame
        cv_results = pd.DataFrame(searcher.cv_results_)
        cv_results_df = cv_results[[
            "rank_test_score", "mean_test_score", "std_test_score",
            "mean_train_score", "params"
        ]].sort_values("rank_test_score").head(10)
        
        logger.info(f"Best score: {best_score:.4f}, Best params: {best_params}")
        
        return best_model, best_params, best_score, cv_results_df
    
    except Exception as e:
        logger.error(f"Hyperparameter tuning failed: {str(e)}")
        return model, {}, 0.0, pd.DataFrame()


def tune_best_models(
    trained_models: dict,
    comparison_df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    problem_type: str,
    top_n: int = 2,
    method: str = "random",
) -> dict:
    """
    Tune the top N best-performing models from the comparison.
    
    Returns:
        Dict of {model_name: {'model': tuned_model, 'params': best_params, 'score': best_score}}
    """
    if comparison_df.empty:
        return {}
    
    top_models = comparison_df.head(top_n)["Model"].tolist()
    tuning_results = {}
    
    for model_name in top_models:
        if model_name not in trained_models:
            continue
        
        model = trained_models[model_name]
        param_grid = get_param_grid(model_name)
        
        if not param_grid:
            logger.info(f"Skipping {model_name}: no tunable parameters")
            tuning_results[model_name] = {
                "model": model,
                "params": {},
                "score": 0.0,
                "cv_results": pd.DataFrame(),
            }
            continue
        
        logger.info(f"Tuning {model_name}...")
        best_model, best_params, best_score, cv_results = tune_model(
            model, X_train, y_train, param_grid,
            method=method, problem_type=problem_type,
        )
        
        tuning_results[model_name] = {
            "model": best_model,
            "params": best_params,
            "score": best_score,
            "cv_results": cv_results,
        }
    
    logger.info(f"Tuning complete for {len(tuning_results)} models")
    return tuning_results
