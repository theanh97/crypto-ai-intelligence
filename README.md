# Crypto AI Intelligence Platform

An AI/ML Intelligence Layer for cryptocurrency markets and on-chain analytics. It combines on-chain wallet behavior, CEX/DEX market feeds, ONNX-accelerated machine learning models, deterministic business rules, and Explainable AI (XAI) into a low-latency FastAPI service.

## Architecture

- **`data_pipeline/`**: On-chain (`Web3.py`) and market (`CCXT` / DEX subgraph) collectors, time-windowed feature engineering, TimescaleDB storage, and Redis feature caching.
- **`ml_core/`**: Offline training, evaluation, ONNX export (`Isolation Forest` for anomaly detection, `Random Forest / LightGBM` for predictive classification), deterministic rule engine, and SHAP/Z-score explainability.
- **`inference_api/`**: High-performance `FastAPI` + `ONNX Runtime` inference service.
- **`backend_integration/`**: Resilient Node.js HTTP client and Express routes for platform integration.
- **`artifacts/`**: Exported `.onnx` models and `metadata.json`.

## Quick Start

### 1. Local Python Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Train Baseline Models & Export ONNX

```bash
python -m ml_core.train
python -m ml_core.evaluate
```

### 3. Run Inference API Locally

```bash
uvicorn inference_api.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Run Tests

```bash
pytest
```

### 5. Docker Compose Stack

```bash
docker compose up --build
```
