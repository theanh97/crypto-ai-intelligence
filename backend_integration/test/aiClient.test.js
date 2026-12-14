import assert from "node:assert/strict";
import test from "node:test";

import { CryptoAIClient } from "../aiClient.js";

test("analyzeWallet returns AI response on 200 OK", async () => {
  const mockPayload = {
    wallet_address: "0x71C7656EC7ab88b098defB751B7401B5f6d8976F",
    chain: "ethereum",
    analysis: { is_anomaly: true, anomaly_score: 0.91, risk_level: "HIGH" },
  };

  const client = new CryptoAIClient({
    baseUrl: "http://mock-ai:8000",
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      json: async () => mockPayload,
    }),
  });

  const result = await client.analyzeWallet({
    walletAddress: "0x71C7656EC7ab88b098defB751B7401B5f6d8976F",
  });
  assert.equal(result.analysis.risk_level, "HIGH");
});

test("analyzeWallet retries on 503 and succeeds", async () => {
  let calls = 0;
  const client = new CryptoAIClient({
    baseUrl: "http://mock-ai:8000",
    maxRetries: 2,
    fetchImpl: async () => {
      calls += 1;
      if (calls === 1) {
        return { ok: false, status: 503, text: async () => "Service Unavailable" };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({ analysis: { risk_level: "LOW" } }),
      };
    },
  });

  const result = await client.analyzeWallet({ walletAddress: "0xabc" });
  assert.equal(calls, 2);
  assert.equal(result.analysis.risk_level, "LOW");
});

test("analyzeWallet returns graceful degraded fallback when AI service is down", async () => {
  const client = new CryptoAIClient({
    baseUrl: "http://mock-ai:8000",
    maxRetries: 1,
    fetchImpl: async () => {
      throw new Error("ECONNREFUSED");
    },
  });

  const result = await client.analyzeWallet({ walletAddress: "0xabc" });
  assert.equal(result.degraded, true);
  assert.equal(result.analysis.risk_level, "UNKNOWN");
});
