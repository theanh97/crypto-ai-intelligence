/**
 * Resilient HTTP client for communicating with the FastAPI Crypto AI Inference service.
 * Supports configurable timeouts, exponential backoff retries, and graceful fallback.
 */

const DEFAULT_TIMEOUT_MS = Number(process.env.AI_CLIENT_TIMEOUT_MS || 3000);
const DEFAULT_MAX_RETRIES = Number(process.env.AI_CLIENT_MAX_RETRIES || 2);
const DEFAULT_BASE_URL = process.env.AI_INFERENCE_URL || "http://localhost:8000";

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class CryptoAIClient {
  /**
   * @param {object} [options]
   * @param {string} [options.baseUrl]
   * @param {number} [options.timeoutMs]
   * @param {number} [options.maxRetries]
   * @param {typeof fetch} [options.fetchImpl]
   */
  constructor(options = {}) {
    this.baseUrl = (options.baseUrl || DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.maxRetries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
    this.fetchImpl = options.fetchImpl || globalThis.fetch;
  }

  /**
   * Execute a POST request with timeout and exponential backoff retries on 5xx/network errors.
   * @param {string} path
   * @param {object} payload
   * @returns {Promise<object>}
   */
  async postWithRetry(path, payload) {
    const url = `${this.baseUrl}${path}`;
    let lastError = null;

    for (let attempt = 0; attempt <= this.maxRetries; attempt += 1) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);

      try {
        const response = await this.fetchImpl(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });

        clearTimeout(timer);

        if (response.ok) {
          return await response.json();
        }

        const errorBody = await response.text();
        const err = new Error(`AI service responded with HTTP ${response.status}: ${errorBody}`);
        err.status = response.status;

        if (response.status < 500) {
          throw err;
        }
        lastError = err;
      } catch (err) {
        clearTimeout(timer);
        if (err.status && err.status < 500) {
          throw err;
        }
        lastError = err;
      }

      if (attempt < this.maxRetries) {
        const backoffMs = 100 * 2 ** attempt;
        await sleep(backoffMs);
      }
    }

    throw lastError || new Error("AI inference request failed after retries.");
  }

  /**
   * Analyze an on-chain wallet, returning a graceful degraded payload if AI service is unavailable.
   * @param {object} params
   * @returns {Promise<object>}
   */
  async analyzeWallet({ walletAddress, chain = "ethereum", isKnownExchange = false, features = null }) {
    const body = {
      wallet_address: walletAddress,
      chain,
      is_known_exchange: isKnownExchange,
      ...(features ? { features } : {}),
    };

    try {
      return await this.postWithRetry("/api/v1/intelligence/wallet/analyze", body);
    } catch (err) {
      return {
        wallet_address: walletAddress,
        chain,
        timestamp: new Date().toISOString(),
        degraded: true,
        error: err.message,
        analysis: {
          is_anomaly: false,
          anomaly_score: 0.0,
          risk_level: "UNKNOWN",
          predicted_signal: "UNAVAILABLE",
          signal_confidence: 0.0,
        },
        explainability: {
          summary: "AI inference service is temporarily unavailable; fallback response returned.",
          triggered_rules: [],
          top_ml_factors: [],
        },
      };
    }
  }

  /**
   * Analyze CEX/DEX market microstructure.
   * @param {object} params
   * @returns {Promise<object>}
   */
  async analyzeMarket({ symbol, features = null }) {
    const body = {
      symbol,
      ...(features ? { features } : {}),
    };
    return this.postWithRetry("/api/v1/intelligence/market/analyze", body);
  }

  /**
   * Request predictive signal classification for a feature vector.
   * @param {object} params
   * @returns {Promise<object>}
   */
  async predictSignal({ entityId, chain = "ethereum", features }) {
    return this.postWithRetry("/api/v1/intelligence/predictions/signal", {
      entity_id: entityId,
      chain,
      features,
    });
  }
}

export default CryptoAIClient;
