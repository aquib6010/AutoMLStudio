"""
eda_report.py — Auto-generated Exploratory Data Analysis report.

Produces interactive Plotly visualizations and text summaries
covering distributions, value counts, missing values, and statistics.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from src.utils import logger


# ============================================
# Layout Defaults
# ============================================

LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E0E0E0"),
    margin=dict(l=40, r=40, t=50, b=40),
)


# ============================================
# EDA Report Generator
# ============================================

def generate_eda_report(df: pd.DataFrame) -> dict:
    """
    Auto-generate a comprehensive EDA report.
    
    Returns:
        Dict with keys:
        - 'summary': text summary
        - 'figures': list of (title, plotly Figure) tuples
        - 'stats': descriptive statistics DataFrame
    """
    report = {
        "summary": _generate_text_summary(df),
        "figures": [],
        "stats": df.describe(include="all").round(3),
    }
    
    # 1. Missing values heatmap
    missing_fig = _plot_missing_values(df)
    if missing_fig:
        report["figures"].append(("Missing Values Overview", missing_fig))
    
    # 2. Distribution plots for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        dist_fig = _plot_numeric_distributions(df, numeric_cols[:12])
        report["figures"].append(("Numeric Feature Distributions", dist_fig))
    
    # 3. Value counts for categorical columns
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if categorical_cols:
        cat_fig = _plot_categorical_distributions(df, categorical_cols[:8])
        if cat_fig:
            report["figures"].append(("Categorical Feature Distributions", cat_fig))
    
    # 4. Correlation matrix
    if len(numeric_cols) > 1:
        from src.visualization import plot_correlation_heatmap
        corr_fig = plot_correlation_heatmap(df, "Feature Correlations")
        report["figures"].append(("Feature Correlations", corr_fig))
    
    logger.info(f"EDA report generated: {len(report['figures'])} figures")
    return report


# ============================================
# Text Summary
# ============================================

def _generate_text_summary(df: pd.DataFrame) -> dict:
    """Generate a text-based summary of the dataset."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    missing = df.isnull().sum()
    
    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric_features": len(numeric_cols),
        "categorical_features": len(categorical_cols),
        "total_missing": int(missing.sum()),
        "missing_pct": round(missing.sum() / (len(df) * len(df.columns)) * 100, 2),
        "duplicates": int(df.duplicated().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
        "columns_with_missing": int((missing > 0).sum()),
    }
    
    return summary


# ============================================
# Missing Values Plot
# ============================================

def _plot_missing_values(df: pd.DataFrame) -> go.Figure:
    """Create a bar chart showing missing values per column."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)
    
    if missing.empty:
        return None
    
    missing_pct = (missing / len(df) * 100).round(2)
    
    fig = go.Figure(go.Bar(
        x=missing.values,
        y=missing.index,
        orientation="h",
        marker=dict(
            color=missing_pct.values,
            colorscale=[[0, "#42A5F5"], [0.5, "#FFB74D"], [1, "#EF5350"]],
            colorbar=dict(title="Missing %"),
        ),
        text=[f"{v} ({p}%)" for v, p in zip(missing.values, missing_pct.values)],
        textposition="auto",
        hovertemplate="<b>%{y}</b><br>Missing: %{x} (%{text})<extra></extra>",
    ))
    
    fig.update_layout(
        title="Missing Values by Column",
        height=max(300, len(missing) * 30),
        **LAYOUT,
    )
    
    return fig


# ============================================
# Numeric Distributions
# ============================================

def _plot_numeric_distributions(
    df: pd.DataFrame,
    columns: list,
) -> go.Figure:
    """Create histograms for numeric columns in a grid layout."""
    n_cols = min(3, len(columns))
    n_rows = (len(columns) + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=columns,
        vertical_spacing=0.08,
        horizontal_spacing=0.08,
    )
    
    colors = ["#667EEA", "#764BA2", "#00D4AA", "#FFB74D", "#42A5F5", "#EF5350",
              "#AB47BC", "#26A69A", "#FFA726", "#78909C", "#EC407A", "#66BB6A"]
    
    for i, col in enumerate(columns):
        row = i // n_cols + 1
        col_idx = i % n_cols + 1
        
        fig.add_trace(
            go.Histogram(
                x=df[col].dropna(),
                nbinsx=30,
                marker_color=colors[i % len(colors)],
                opacity=0.8,
                name=col,
                showlegend=False,
            ),
            row=row, col=col_idx,
        )
    
    fig.update_layout(
        height=max(300, n_rows * 250),
        **LAYOUT,
    )
    
    return fig


# ============================================
# Categorical Distributions
# ============================================

def _plot_categorical_distributions(
    df: pd.DataFrame,
    columns: list,
) -> go.Figure:
    """Create bar charts for categorical columns showing value counts."""
    # Filter to columns with reasonable cardinality
    valid_cols = [c for c in columns if df[c].nunique() <= 30]
    
    if not valid_cols:
        return None
    
    n_cols = min(2, len(valid_cols))
    n_rows = (len(valid_cols) + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=valid_cols,
        vertical_spacing=0.1,
        horizontal_spacing=0.1,
    )
    
    colors = ["#667EEA", "#764BA2", "#00D4AA", "#FFB74D", "#42A5F5", "#EF5350"]
    
    for i, col in enumerate(valid_cols):
        row = i // n_cols + 1
        col_idx = i % n_cols + 1
        
        vc = df[col].value_counts().head(15)
        
        fig.add_trace(
            go.Bar(
                x=vc.index.astype(str),
                y=vc.values,
                marker_color=colors[i % len(colors)],
                name=col,
                showlegend=False,
            ),
            row=row, col=col_idx,
        )
    
    fig.update_layout(
        height=max(300, n_rows * 300),
        **LAYOUT,
    )
    
    return fig
