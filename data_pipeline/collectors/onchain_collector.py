"""On-chain transaction collector supporting Web3 RPC and deterministic mock mode."""

import hashlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from web3 import Web3

logger = logging.getLogger(__name__)

# Sample well-known CEX hot wallets (lowercase) for inflow/outflow tagging
KNOWN_EXCHANGE_WALLETS: frozenset[str] = frozenset(
    {
        "0x28c6c06298d514db089934071355e5743bf21d60",  # Binance Hot Wallet
        "0x21a31ee1afc51d94c2efccaa2092ad1028285549",  # Binance
        "0x71660c4005ba85c37ccec55d0c4493e66fe775d3",  # Coinbase
        "0x2910543af39aba0cd09dbb2d50200b3e800a63d2",  # Kraken
    }
)


@dataclass(frozen=True)
class OnchainTransaction:
    """Normalized on-chain transaction representation."""

    tx_hash: str
    chain: str
    block_number: int
    block_timestamp: datetime
    from_address: str
    to_address: str | None
    value_usd: float
    gas_price_gwei: float
    is_contract_creation: bool
    internal_tx_count: int
    dex_slippage_bps: float
    is_cex_inflow: bool
    is_cex_outflow: bool


class OnchainCollector:
    """Collects EVM wallet transactions via Web3 RPC or deterministic mock data."""

    def __init__(
        self,
        rpc_url: str = "",
        use_mock: bool = True,
        known_exchanges: Iterable[str] = KNOWN_EXCHANGE_WALLETS,
        eth_price_usd: float = 3200.0,
    ) -> None:
        self._use_mock = use_mock or not rpc_url
        self._known_exchanges = frozenset(addr.lower() for addr in known_exchanges)
        self._eth_price_usd = eth_price_usd
        self._w3 = Web3(Web3.HTTPProvider(rpc_url)) if not self._use_mock else None

    def fetch_wallet_transactions(
        self,
        wallet_address: str,
        chain: str = "ethereum",
        lookback_blocks: int = 500,
    ) -> list[OnchainTransaction]:
        """Fetch recent transactions involving `wallet_address`."""
        normalized = wallet_address.lower()
        if self._use_mock:
            return self._generate_mock_transactions(normalized, chain)

        assert self._w3 is not None
        if not self._w3.is_connected():
            logger.warning("Web3 RPC unreachable; falling back to mock transactions.")
            return self._generate_mock_transactions(normalized, chain)

        latest_block = self._w3.eth.block_number
        start_block = max(0, latest_block - lookback_blocks)
        results: list[OnchainTransaction] = []

        for block_num in range(start_block, latest_block + 1):
            block = self._w3.eth.get_block(block_num, full_transactions=True)
            block_ts = datetime.fromtimestamp(block["timestamp"], tz=UTC)
            for tx in block["transactions"]:
                tx_from = (tx.get("from") or "").lower()
                tx_to = (tx.get("to") or "").lower() or None
                if tx_from != normalized and tx_to != normalized:
                    continue

                value_eth = float(self._w3.from_wei(tx.get("value", 0), "ether"))
                gas_gwei = float(self._w3.from_wei(tx.get("gasPrice", 0), "gwei"))
                results.append(
                    OnchainTransaction(
                        tx_hash=tx["hash"].hex(),
                        chain=chain.lower(),
                        block_number=block_num,
                        block_timestamp=block_ts,
                        from_address=tx_from,
                        to_address=tx_to,
                        value_usd=value_eth * self._eth_price_usd,
                        gas_price_gwei=gas_gwei,
                        is_contract_creation=tx_to is None,
                        internal_tx_count=1,
                        dex_slippage_bps=0.0,
                        is_cex_inflow=tx_to in self._known_exchanges,
                        is_cex_outflow=tx_from in self._known_exchanges,
                    )
                )
        return results

    def _generate_mock_transactions(
        self, wallet_address: str, chain: str
    ) -> list[OnchainTransaction]:
        """Generate deterministic synthetic transactions for local testing."""
        now = datetime.now(UTC)
        seed = int(hashlib.sha256(wallet_address.encode("utf-8")).hexdigest()[:8], 16)
        txs: list[OnchainTransaction] = []
        binance_hot = next(iter(self._known_exchanges))

        for i in range(15):
            age_hours = (i + 1) * 36
            base_val = 1500.0 + ((seed + i * 313) % 4500)
            is_inflow = i % 5 == 0
            txs.append(
                OnchainTransaction(
                    tx_hash=f"0x{hashlib.sha256(f'{wallet_address}:{i}'.encode()).hexdigest()}",
                    chain=chain.lower(),
                    block_number=21_000_000 - i * 250,
                    block_timestamp=now - timedelta(hours=age_hours),
                    from_address=wallet_address,
                    to_address=binance_hot if is_inflow else f"0xcontract{i:032x}",
                    value_usd=base_val,
                    gas_price_gwei=22.0 + (i % 7) * 3.0,
                    is_contract_creation=(i % 11 == 0),
                    internal_tx_count=1 + (i % 4),
                    dex_slippage_bps=12.0 + (i % 5) * 4.0,
                    is_cex_inflow=is_inflow,
                    is_cex_outflow=False,
                )
            )
        return txs
