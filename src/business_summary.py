"""
business_summary.py — Auto-generate non-technical business summaries.

Translates ML results into executive-friendly language that
non-technical stakeholders can understand — a critical consulting skill.
"""

import pandas as pd
import numpy as np
from src.utils import logger


# ============================================
# Business Summary Generator
# ============================================

def generate_business_summary(
    dataset_info: dict,
    problem_type: str,
    target_column: str,
    comparison_df: pd.DataFrame,
    best_model_name: str,
    best_metrics: dict,
    selected_features: list,
    preprocessing_metadata: dict = None,
    quality_score: dict = None,
) -> dict:
    """
    Generate a comprehensive business-friendly summary of the ML analysis.
    
    Translates technical metrics into actionable business insights.
    
    Returns:
        Dict with sections: executive_summary, data_quality, model_performance,
        key_insights, recommendations, limitations.
    """
    summary = {}
    
    # ---- Executive Summary ----
    if problem_type == "classification":
        primary_metric = best_metrics.get("Accuracy", best_metrics.get("F1-Score", 0))
        metric_name = "accuracy"
        performance_desc = _describe_classification_performance(primary_metric)
    else:
        primary_metric = best_metrics.get("R² Score", 0)
        metric_name = "R² score"
        performance_desc = _describe_regression_performance(primary_metric)
    
    summary["executive_summary"] = (
        f"### Executive Summary\n\n"
        f"We analyzed a dataset of **{dataset_info['shape'][0]:,} records** with "
        f"**{dataset_info['shape'][1]} variables** to predict **{target_column}**.\n\n"
        f"After testing **{len(comparison_df)} different models**, the best performer was "
        f"**{best_model_name}** with a {metric_name} of **{primary_metric:.1%}**. "
        f"{performance_desc}\n\n"
        f"The model uses **{len(selected_features)} key features** to make predictions."
    )
    
    # ---- Data Quality Section ----
    missing_pct = dataset_info.get('total_missing', 0) / (dataset_info['shape'][0] * dataset_info['shape'][1]) * 100 if dataset_info['shape'][0] > 0 else 0
    
    quality_text = f"### Data Quality Assessment\n\n"
    if quality_score:
        quality_text += f"- **Overall Quality Score:** {quality_score['overall_score']}/100 (Grade: {quality_score['grade']})\n"
    quality_text += (
        f"- **Dataset Size:** {dataset_info['shape'][0]:,} rows × {dataset_info['shape'][1]} columns\n"
        f"- **Missing Data:** {missing_pct:.1f}% "
        f"({'✅ Minimal — reliable for analysis' if missing_pct < 5 else '⚠️ Significant — imputation was applied'})\n"
        f"- **Duplicate Records:** {dataset_info.get('duplicates', 0):,} "
        f"({'✅ None found' if dataset_info.get('duplicates', 0) == 0 else '🔧 Removed during preprocessing'})\n"
    )
    
    if preprocessing_metadata:
        steps = preprocessing_metadata.get("steps_applied", [])
        quality_text += f"- **Cleaning Steps Applied:** {', '.join(steps).replace('_', ' ').title()}\n"
    
    summary["data_quality"] = quality_text
    
    # ---- Model Performance ----
    perf_text = f"### Model Performance Comparison\n\n"
    perf_text += f"We evaluated {len(comparison_df)} models:\n\n"
    
    for i, (_, row) in enumerate(comparison_df.iterrows()):
        model = row["Model"]
        rank_emoji = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"{i+1}."
        
        if problem_type == "classification":
            score = row.get("F1-Score", row.get("Accuracy", 0))
            perf_text += f"- {rank_emoji} **{model}**: {score:.1%} F1-Score\n"
        else:
            score = row.get("R² Score", 0)
            perf_text += f"- {rank_emoji} **{model}**: {score:.4f} R² Score\n"
    
    perf_text += f"\n**Selected Model:** {best_model_name}\n"
    summary["model_performance"] = perf_text
    
    # ---- Key Insights ----
    insights = "### Key Insights\n\n"
    
    # Feature insights
    insights += f"**Top Predictive Features:**\n"
    for i, feat in enumerate(selected_features[:5], 1):
        insights += f"{i}. `{feat}`\n"
    
    if len(selected_features) > 5:
        insights += f"   _(+ {len(selected_features) - 5} more features)_\n"
    
    # Model comparison insights
    if len(comparison_df) > 1:
        best_score = comparison_df.iloc[0]["F1-Score"] if problem_type == "classification" else comparison_df.iloc[0].get("R² Score", 0)
        worst_score = comparison_df.iloc[-1]["F1-Score"] if problem_type == "classification" else comparison_df.iloc[-1].get("R² Score", 0)
        spread = abs(best_score - worst_score)
        
        if spread < 0.05:
            insights += "\n📊 **Finding:** All models performed similarly, suggesting the data has clear patterns that are easy to learn.\n"
        elif spread > 0.2:
            insights += "\n📊 **Finding:** Large performance gap between models — the winning model captures complex patterns others miss.\n"
    
    summary["key_insights"] = insights
    
    # ---- Recommendations ----
    recs = "### Recommendations\n\n"
    
    if problem_type == "classification":
        acc = best_metrics.get("Accuracy", 0)
        if acc > 0.95:
            recs += "✅ **Model is production-ready** — High accuracy suggests reliable predictions.\n"
            recs += "⚠️ Verify the model isn't overfitting by testing on truly unseen data.\n"
        elif acc > 0.8:
            recs += "✅ **Model shows good performance** — Suitable for decision support.\n"
            recs += "💡 Consider collecting more data or engineering additional features.\n"
        else:
            recs += "⚠️ **Model needs improvement** — Consider:\n"
            recs += "  - Collecting more training data\n"
            recs += "  - Engineering domain-specific features\n"
            recs += "  - Trying deep learning approaches\n"
    else:
        r2 = best_metrics.get("R² Score", 0)
        if r2 > 0.9:
            recs += "✅ **Excellent predictive power** — Model explains >90% of variance.\n"
        elif r2 > 0.7:
            recs += "✅ **Good predictive power** — Model captures main trends.\n"
            recs += "💡 Residual analysis may reveal missing features.\n"
        else:
            recs += "⚠️ **Moderate performance** — Consider:\n"
            recs += "  - Non-linear feature transformations\n"
            recs += "  - Additional data sources\n"
            recs += "  - Domain expert consultation\n"
    
    summary["recommendations"] = recs
    
    # ---- Limitations ----
    summary["limitations"] = (
        "### Limitations & Caveats\n\n"
        "- Model performance is based on the provided dataset only\n"
        "- Past performance does not guarantee future accuracy\n"
        "- The model should be retrained periodically as new data becomes available\n"
        "- Feature distributions may shift over time (concept drift)\n"
        "- Predictions are statistical estimates, not certainties\n"
    )
    
    logger.info("Business summary generated")
    return summary


# ============================================
# Helper Functions
# ============================================

def _describe_classification_performance(accuracy: float) -> str:
    """Generate performance description for classification."""
    if accuracy >= 0.95:
        return "This represents **excellent performance**, meaning the model correctly classifies the vast majority of cases."
    elif accuracy >= 0.85:
        return "This represents **strong performance**, suitable for most business applications."
    elif accuracy >= 0.75:
        return "This represents **good performance**, though there is room for improvement with additional data or features."
    elif accuracy >= 0.60:
        return "This represents **moderate performance**. The model is better than random guessing but may benefit from more data."
    else:
        return "This represents **limited performance**. We recommend reviewing the data quality and feature selection."


def _describe_regression_performance(r2_score: float) -> str:
    """Generate performance description for regression."""
    if r2_score >= 0.9:
        return f"The model explains **{r2_score:.0%}** of the variance in the target, indicating excellent predictive capability."
    elif r2_score >= 0.7:
        return f"The model explains **{r2_score:.0%}** of the variance, capturing the major trends in the data."
    elif r2_score >= 0.5:
        return f"The model explains **{r2_score:.0%}** of the variance. Additional features could improve predictions."
    else:
        return f"The model explains only **{r2_score:.0%}** of the variance. The relationship may be highly non-linear."


def format_summary_for_display(summary: dict) -> str:
    """Combine all summary sections into a single formatted string."""
    sections = [
        summary.get("executive_summary", ""),
        summary.get("data_quality", ""),
        summary.get("model_performance", ""),
        summary.get("key_insights", ""),
        summary.get("recommendations", ""),
        summary.get("limitations", ""),
    ]
    return "\n\n---\n\n".join(s for s in sections if s)
