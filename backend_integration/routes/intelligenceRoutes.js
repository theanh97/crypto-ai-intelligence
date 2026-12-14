/**
 * Sample Express router integrating the Crypto AI Intelligence service
 * into an existing Node.js backend API.
 */

import { CryptoAIClient } from "../aiClient.js";

/**
 * Attach intelligence routes to an Express-compatible router instance.
 * @param {import("express").Router} router
 * @param {CryptoAIClient} [aiClient]
 */
export function registerIntelligenceRoutes(router, aiClient = new CryptoAIClient()) {
  router.post("/wallet/analyze", async (req, res, next) => {
    try {
      const { wallet_address: walletAddress, chain, is_known_exchange: isKnownExchange, features } =
        req.body || {};

      if (!walletAddress) {
        return res.status(400).json({ error: "wallet_address is required." });
      }

      const result = await aiClient.analyzeWallet({
        walletAddress,
        chain,
        isKnownExchange,
        features,
      });
      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });

  router.post("/market/analyze", async (req, res, next) => {
    try {
      const { symbol, features } = req.body || {};
      if (!symbol) {
        return res.status(400).json({ error: "symbol is required." });
      }

      const result = await aiClient.analyzeMarket({ symbol, features });
      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });

  router.post("/predictions/signal", async (req, res, next) => {
    try {
      const { entity_id: entityId, chain, features } = req.body || {};
      if (!entityId || !features) {
        return res.status(400).json({ error: "entity_id and features are required." });
      }

      const result = await aiClient.predictSignal({ entityId, chain, features });
      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });

  return router;
}
