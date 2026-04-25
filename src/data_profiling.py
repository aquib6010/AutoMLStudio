"""
data_profiling.py — Advanced statistical data profiling.

Goes beyond basic EDA to provide statistical tests including normality
tests, chi-squared tests, and data quality scoring — demonstrating
rigorous statistical analysis skills.
"""

import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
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
# Statistical Tests
# ============================================

def normality_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run Shapiro-Wilk and D'Agostino normality tests on numeric columns.
    
    These tests determine if data follows a normal (Gaussian) distribution,
    which matters for choosing appropriate ML algorithms and transformations.
    
    Returns:
        DataFrame with test statistics and p-values per column.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    results = []
    
    for col in numeric_cols:
        data = df[col].dropna()
        
        if len(data) < 8:
            continue
        
        # Sample for Shapiro-Wilk (max 5000 for performance)
        sample = data.sample(min(5000, len(data)), random_state=42)
        
        try:
            # Shapiro-Wilk test
            shapiro_stat, shapiro_p = stats.shapiro(sample)
        except Exception:
            shapiro_stat, shapiro_p = None, None
        
        try:
            # D'Agostino-Pearson test (needs n >= 20)
            if len(data) >= 20:
                dagostino_stat, dagostino_p = stats.normaltest(sample)
            else:
                dagostino_stat, dagostino_p = None, None
        except Exception:
            dagostino_stat, dagostino_p = None, None
        
        # Skewness and Kurtosis
        skewness = float(data.skew())
        kurtosis = float(data.kurtosis())
        
        # Interpretation
        is_normal = (shapiro_p or 0) > 0.05
        
        results.append({
            "Column": col,
            "Shapiro-Wilk Stat": round(shapiro_stat, 4) if shapiro_stat else "N/A",
            "Shapiro p-value": round(shapiro_p, 4) if shapiro_p else "N/A",
            "D'Agostino Stat": round(dagostino_stat, 4) if dagostino_stat else "N/A",
            "D'Agostino p-value": round(dagostino_p, 4) if dagostino_p else "N/A",
            "Skewness": round(skewness, 4),
            "Kurtosis": round(kurtosis, 4),
            "Normal (α=0.05)": "✅ Yes" if is_normal else "❌ No",
        })
    
    logger.info(f"Normality tests completed for {len(results)} columns")
    return pd.DataFrame(results)


def chi_squared_test(
    df: pd.DataFrame,
    col1: str,
    col2: str,
) -> dict:
    """
    Perform Chi-Squared test of independence between two categorical columns.
    
    Tests whether there is a statistically significant relationship between
    two categorical variables — useful for feature selection.
    
    Returns:
        Dict with chi2 statistic, p-value, degrees of freedom, and interpretation.
    """
    contingency_table = pd.crosstab(df[col1], df[col2])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
    
    # Cramér's V for effect size
    n = contingency_table.sum().sum()
    min_dim = min(contingency_table.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
    
    result = {
        "column_1": col1,
        "column_2": col2,
        "chi2_statistic": round(chi2, 4),
        "p_value": round(p_value, 6),
        "degrees_of_freedom": dof,
        "cramers_v": round(cramers_v, 4),
        "significant": p_value < 0.05,
        "interpretation": (
            f"Significant relationship (p={p_value:.4f} < 0.05, V={cramers_v:.3f})"
            if p_value < 0.05
            else f"No significant relationship (p={p_value:.4f} ≥ 0.05)"
        ),
    }
    
    logger.info(f"Chi-squared test: {col1} vs {col2} → p={p_value:.4f}")
    return result


def correlation_significance_test(
    df: pd.DataFrame,
    target_column: str,
) -> pd.DataFrame:
    """
    Test statistical significance of correlations with the target.
    
    Uses Pearson correlation with p-value testing to identify
    features that have a statistically significant linear relationship.
    
    Returns:
        DataFrame with correlation, p-value, and significance per feature.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if target_column not in numeric_cols:
        return pd.DataFrame()
    
    feature_cols = [c for c in numeric_cols if c != target_column]
    results = []
    
    for col in feature_cols:
        data = df[[col, target_column]].dropna()
        
        if len(data) < 3:
            continue
        
        corr, p_value = stats.pearsonr(data[col], data[target_column])
        
        # Spearman (non-parametric) for comparison
        spearman_corr, spearman_p = stats.spearmanr(data[col], data[target_column])
        
        results.append({
            "Feature": col,
            "Pearson r": round(corr, 4),
            "Pearson p-value": round(p_value, 6),
            "Spearman ρ": round(spearman_corr, 4),
            "Spearman p-value": round(spearman_p, 6),
            "Significant": "✅" if p_value < 0.05 else "❌",
            "Strength": _correlation_strength(abs(corr)),
        })
    
    result_df = pd.DataFrame(results).sort_values("Pearson p-value")
    logger.info(f"Correlation significance tests for {len(results)} features")
    return result_df


def _correlation_strength(abs_corr: float) -> str:
    """Classify correlation strength."""
    if abs_corr >= 0.8:
        return "🔴 Very Strong"
    elif abs_corr >= 0.6:
        return "🟠 Strong"
    elif abs_corr >= 0.4:
        return "🟡 Moderate"
    elif abs_corr >= 0.2:
        return "🟢 Weak"
    else:
        return "⚪ Negligible"


# ============================================
# Data Quality Scoring
# ============================================

def compute_data_quality_score(df: pd.DataFrame) -> dict:
    """
    Compute a comprehensive data quality score (0-100).
    
    Evaluates:
    - Completeness (missing values)
    - Uniqueness (duplicates)
    - Consistency (data type uniformity)
    - Validity (outlier ratio)
    
    Returns:
        Dict with overall score and component scores.
    """
    total_cells = df.shape[0] * df.shape[1]
    
    # 1. Completeness Score (0-25)
    missing_ratio = df.isnull().sum().sum() / total_cells if total_cells > 0 else 0
    completeness = max(0, 25 * (1 - missing_ratio))
    
    # 2. Uniqueness Score (0-25)
    duplicate_ratio = df.duplicated().sum() / len(df) if len(df) > 0 else 0
    uniqueness = max(0, 25 * (1 - duplicate_ratio))
    
    # 3. Consistency Score (0-25)
    # Check for mixed types in columns
    consistency_issues = 0
    for col in df.columns:
        if df[col].dtype == 'object':
            # Check if object column has numeric-like values
            numeric_count = pd.to_numeric(df[col], errors='coerce').notna().sum()
            if 0 < numeric_count < len(df[col].dropna()):
                consistency_issues += 1
    
    consistency_ratio = consistency_issues / len(df.columns) if len(df.columns) > 0 else 0
    consistency = max(0, 25 * (1 - consistency_ratio))
    
    # 4. Validity Score (0-25)
    # Based on outlier percentage
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    total_outliers = 0
    total_numeric_values = 0
    
    for col in numeric_cols:
        data = df[col].dropna()
        if len(data) > 0:
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)).sum()
            total_outliers += outliers
            total_numeric_values += len(data)
    
    outlier_ratio = total_outliers / total_numeric_values if total_numeric_values > 0 else 0
    validity = max(0, 25 * (1 - min(outlier_ratio * 5, 1)))  # 20% outliers = 0 score
    
    overall = round(completeness + uniqueness + consistency + validity, 1)
    
    quality = {
        "overall_score": overall,
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "consistency": round(consistency, 1),
        "validity": round(validity, 1),
        "grade": _quality_grade(overall),
        "details": {
            "missing_ratio": round(missing_ratio * 100, 2),
            "duplicate_ratio": round(duplicate_ratio * 100, 2),
            "consistency_issues": consistency_issues,
            "outlier_ratio": round(outlier_ratio * 100, 2),
        },
    }
    
    logger.info(f"Data quality score: {overall}/100 ({quality['grade']})")
    return quality


def _quality_grade(score: float) -> str:
    """Assign a letter grade to the quality score."""
    if score >= 90:
        return "A+"
    elif score >= 80:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 60:
        return "C"
    elif score >= 50:
        return "D"
    else:
        return "F"


# ============================================
# Data Quality Visualization
# ============================================

def plot_quality_gauge(quality_score: dict) -> go.Figure:
    """Create a gauge chart for the overall data quality score."""
    score = quality_score["overall_score"]
    grade = quality_score["grade"]
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        title=dict(text=f"Data Quality Score — Grade: {grade}", font=dict(size=18, color="#E0E0E0")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#9CA3AF"),
            bar=dict(color="#667EEA"),
            bgcolor="rgba(26, 31, 46, 0.7)",
            borderwidth=2,
            bordercolor="rgba(102, 126, 234, 0.3)",
            steps=[
                dict(range=[0, 50], color="rgba(239, 83, 80, 0.3)"),
                dict(range=[50, 75], color="rgba(255, 183, 77, 0.3)"),
                dict(range=[75, 100], color="rgba(0, 212, 170, 0.3)"),
            ],
            threshold=dict(
                line=dict(color="#00D4AA", width=4),
                thickness=0.75,
                value=score,
            ),
        ),
    ))
    
    fig.update_layout(
        height=300,
        **LAYOUT,
    )
    
    return fig


def plot_quality_breakdown(quality_score: dict) -> go.Figure:
    """Create a radar chart showing quality component breakdown."""
    categories = ["Completeness", "Uniqueness", "Consistency", "Validity"]
    values = [
        quality_score["completeness"],
        quality_score["uniqueness"],
        quality_score["consistency"],
        quality_score["validity"],
    ]
    # Close the radar
    categories.append(categories[0])
    values.append(values[0])
    
    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=categories,
        fill="toself",
        fillcolor="rgba(102, 126, 234, 0.2)",
        line=dict(color="#667EEA", width=2),
        marker=dict(size=8, color="#764BA2"),
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 25], gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=350,
        title=dict(text="Quality Breakdown (max 25 each)", font=dict(size=16, color="#E0E0E0")),
        **LAYOUT,
    )
    
    return fig


# ============================================
# Full Profiling Report
# ============================================

def generate_profiling_report(
    df: pd.DataFrame,
    target_column: str = None,
) -> dict:
    """
    Generate a comprehensive statistical profiling report.
    
    Returns:
        Dict containing all statistical test results, quality scores,
        and visualization figures.
    """
    report = {
        "quality_score": compute_data_quality_score(df),
        "normality_tests": normality_tests(df),
        "figures": [],
    }
    
    # Quality visualizations
    report["figures"].append(("Data Quality Score", plot_quality_gauge(report["quality_score"])))
    report["figures"].append(("Quality Breakdown", plot_quality_breakdown(report["quality_score"])))
    
    # Correlation significance
    if target_column:
        report["correlation_significance"] = correlation_significance_test(df, target_column)
    
    logger.info("Full profiling report generated")
    return report
