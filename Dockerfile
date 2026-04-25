# ============================================
# AutoML Studio — Dockerfile
# ============================================
# Multi-stage build for production deployment
#
# WHAT IS THIS FILE?
# This Dockerfile is a "recipe" that tells Docker how to build
# a container image for your app. Think of it as instructions
# to set up a fresh computer with everything your app needs.
#
# HOW TO USE:
#   docker build -t automl-studio .
#   docker run -p 8501:8501 automl-studio
#   Then open http://localhost:8501 in your browser
# ============================================

# Stage 1: Use Python 3.11 slim image (smaller than full image)
FROM python:3.11-slim as base

# Set environment variables
# PYTHONDONTWRITEBYTECODE: Prevents Python from creating .pyc files (saves space)
# PYTHONUNBUFFERED: Ensures print statements appear in Docker logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Set working directory inside the container
WORKDIR /app

# Install system dependencies needed by some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker caches this layer)
# This means if your code changes but requirements don't,
# Docker won't reinstall all packages — saves rebuild time!
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Create directories for logs and exports
RUN mkdir -p logs experiments exported_models

# Expose the Streamlit port
# This tells Docker: "This container listens on port 8501"
EXPOSE 8501

# Health check — Docker can verify the app is running
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Start the Streamlit application
# This is the command that runs when the container starts
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
