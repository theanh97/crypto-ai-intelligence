"""Integration tests for the FastAPI inference endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from inference_api.app.config import InferenceSettings, get_inference_settings
from inference_api.app.main import create_app


def test_api_endpoints_end_to_end(trained_artifacts_dir: Path) -> None:
    get_inference_settings.cache_clear()

    def override_settings() -> InferenceSettings:
        return InferenceSettings(
            model_dir=trained_artifacts_dir,
            use_mock_providers=True,
        )

    import inference_api.app.main as main_mod

    original_getter = main_mod.get_inference_settings
    main_mod.get_inference_settings = override_settings
    try:
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            ready = client.get("/ready")
            assert ready.status_code == 200
            assert ready.json()["onnx_loaded"] is True

            wallet_resp = client.post(
                "/api/v1/intelligence/wallet/analyze",
                json={
                    "wallet_address": "0x71C7656EC7ab88b098defB751B7401B5f6d8976F",
                    "chain": "ethereum",
                    "features": {
                        "tx_count_1h": 1.0,
                        "tx_count_24h": 2.0,
                        "tx_count_7d": 3.0,
                        "tx_value_usd": 750000.0,
                        "tx_value_mean_30d": 12000.0,
                        "tx_value_max_30d": 750000.0,
                        "tx_value_zscore_30d": 6.2,
                        "new_contract_interaction_ratio": 0.0,
                        "holding_period_avg_days": 195.0,
                        "cex_inflow_ratio_24h": 0.95,
                        "cex_outflow_ratio_24h": 0.0,
                        "dormant_days": 210.0,
                        "gas_price_ratio_network_avg": 2.4,
                        "internal_tx_complexity": 2.0,
                        "dex_slippage_bps": 15.0,
                    },
                },
            )
            assert wallet_resp.status_code == 200
            body = wallet_resp.json()
            assert body["analysis"]["is_anomaly"] is True
            assert body["analysis"]["risk_level"] in {"HIGH", "CRITICAL"}
            assert len(body["explainability"]["top_ml_factors"]) == 3

            market_resp = client.post(
                "/api/v1/intelligence/market/analyze",
                json={"symbol": "ETH/USDT"},
            )
            assert market_resp.status_code == 200
            assert market_resp.json()["symbol"] == "ETH/USDT"

            pred_resp = client.post(
                "/api/v1/intelligence/predictions/signal",
                json={
                    "entity_id": "0x71C7656EC7ab88b098defB751B7401B5f6d8976F",
                    "chain": "ethereum",
                    "features": {"tx_value_usd": 50000.0, "cex_outflow_ratio_24h": 0.9},
                },
            )
            assert pred_resp.status_code == 200
            assert "predicted_signal" in pred_resp.json()
    finally:
        main_mod.get_inference_settings = original_getter
