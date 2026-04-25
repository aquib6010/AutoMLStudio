# 🚀 AutoML Studio

A production-ready AutoML web application that automates the entire machine learning pipeline — from data upload to model deployment.

## Features

- 📊 **Smart Data Analysis** — Auto-detect data types, missing values, outliers
- 🧹 **Automated Preprocessing** — One-click data cleaning and feature engineering  
- 🤖 **Multi-Model Training** — Train 4+ models simultaneously
- 📈 **Interactive Dashboards** — Plotly-powered visualizations
- 🧠 **Explainable AI** — SHAP-powered model explanations
- 🎯 **Prediction Interface** — Make predictions with new data
- 💾 **Model Export** — Download trained models as `.pkl` files
- 🐳 **Docker Support** — One-command deployment

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or with Docker directly
docker build -t automl-studio .
docker run -p 8501:8501 automl-studio
```

Then open **http://localhost:8501** in your browser.

## Project Structure

```
AutoML/
├── app.py                     # Main entry point
├── requirements.txt           # Dependencies
├── Dockerfile                 # Docker configuration
├── docker-compose.yml         # Docker Compose config
├── .streamlit/config.toml     # Streamlit theme
├── src/                       # Core modules
│   ├── data_handler.py        # Data loading & analysis
│   ├── preprocessing.py       # Data cleaning pipeline
│   ├── feature_engineering.py # Feature selection & scaling
│   ├── model_trainer.py       # Model training pipeline
│   ├── evaluation.py          # Metrics & comparison
│   ├── hyperparameter_tuning.py # GridSearch/RandomSearch
│   ├── visualization.py       # Plotly charts
│   ├── explainability.py      # SHAP integration
│   ├── eda_report.py          # Auto EDA report
│   └── utils.py               # Logging & helpers
└── pages/                     # Streamlit pages
    ├── 1_📊_Data_Upload.py
    ├── 2_🧹_Preprocessing.py
    ├── 3_🤖_Model_Training.py
    ├── 4_📈_Results.py
    └── 5_🎯_Prediction.py
```

## Tech Stack

| Technology | Purpose |
|:---|:---|
| Streamlit | Frontend framework |
| Scikit-learn | Machine learning models |
| XGBoost | Gradient boosting |
| Plotly | Interactive visualizations |
| SHAP | Model explainability |
| Joblib | Model serialization |
| Docker | Containerized deployment |
