"""Etapa G/H (Sección 11.3): Shadow Mode y Execution Engine aislado para Binance Futures Testnet."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol
from urllib.parse import urlencode

import numpy as np
import requests

from .decision_risk import DecisionEngine, DecisionProposal, MarketSnapshot, PositionState, RiskEngine, RiskVerdict
from .prediction_engine import PredictionOutput


@dataclass
class OrderRequest:
    instrument: str
    side: str  # "BUY" | "SELL"
    qty: float
    order_type: str = "MARKET"
    client_order_id: str = ""
    reduce_only: bool = False


@dataclass
class OrderReceipt:
    client_order_id: str
    exchange_order_id: str
    instrument: str
    side: str
    requested_qty: float
    filled_qty: float
    avg_price: float
    fee_usd: float
    status: str  # "FILLED" | "PARTIALLY_FILLED" | "REJECTED" | "DUPLICATE_IGNORED"
    timestamp_ms: int
    raw_info: Dict[str, object] = field(default_factory=dict)


class ExchangeBackend(Protocol):
    def place_order(self, req: OrderRequest, mark_price: float) -> OrderReceipt: ...
    def cancel_all_orders(self, instrument: str) -> int: ...
    def get_position_qty(self, instrument: str) -> float: ...


class PaperExchangeBackend:
    """
    Simulador determinístico offline de Binance Futures Testnet.
    Soporta comisiones, slippage, fills parciales y reconciliación de posición.
    """

    def __init__(
        self,
        initial_equity: float = 10_000.0,
        fee_bps: float = 4.0,
        slippage_bps: float = 1.5,
        partial_fill_ratio: float = 1.0,
    ) -> None:
        self.initial_equity = float(initial_equity)
        self.cash_balance = float(initial_equity)
        self.fee_bps = float(fee_bps)
        self.slippage_bps = float(slippage_bps)
        self.partial_fill_ratio = float(np.clip(partial_fill_ratio, 0.05, 1.0))

        self.positions: Dict[str, float] = {}
        self.entry_prices: Dict[str, float] = {}
        self.orders_by_cid: Dict[str, OrderReceipt] = {}
        self._order_seq = 0
        self.total_fees_usd = 0.0

    def place_order(self, req: OrderRequest, mark_price: float) -> OrderReceipt:
        if req.client_order_id in self.orders_by_cid:
            prev = self.orders_by_cid[req.client_order_id]
            return OrderReceipt(
                client_order_id=prev.client_order_id,
                exchange_order_id=prev.exchange_order_id,
                instrument=prev.instrument,
                side=prev.side,
                requested_qty=prev.requested_qty,
                filled_qty=0.0,
                avg_price=prev.avg_price,
                fee_usd=0.0,
                status="DUPLICATE_IGNORED",
                timestamp_ms=prev.timestamp_ms,
            )

        self._order_seq += 1
        filled_qty = abs(float(req.qty)) * self.partial_fill_ratio
        slip = self.slippage_bps * 1e-4
        exec_price = mark_price * (1.0 + slip) if req.side == "BUY" else mark_price * (1.0 - slip)
        notional = filled_qty * exec_price
        fee_usd = notional * (self.fee_bps * 1e-4)
        self.total_fees_usd += fee_usd
        self.cash_balance -= fee_usd

        signed_delta = filled_qty if req.side == "BUY" else -filled_qty
        cur_qty = self.positions.get(req.instrument, 0.0)
        cur_entry = self.entry_prices.get(req.instrument, exec_price)
        new_qty = cur_qty + signed_delta

        # Realize PnL when reducing or flipping position
        if cur_qty != 0.0 and np.sign(cur_qty) != np.sign(signed_delta):
            closed_qty = min(abs(cur_qty), abs(signed_delta))
            pnl = closed_qty * (exec_price - cur_entry) * np.sign(cur_qty)
            self.cash_balance += pnl
            if abs(new_qty) > 1e-12 and np.sign(new_qty) != np.sign(cur_qty):
                self.entry_prices[req.instrument] = exec_price
            elif abs(new_qty) <= 1e-12:
                self.entry_prices[req.instrument] = 0.0
        elif abs(new_qty) > 1e-12:
            # Weighted average entry price
            self.entry_prices[req.instrument] = (
                abs(cur_qty) * cur_entry + abs(signed_delta) * exec_price
            ) / abs(new_qty)

        self.positions[req.instrument] = 0.0 if abs(new_qty) <= 1e-12 else new_qty
        status = "FILLED" if self.partial_fill_ratio >= 0.9999 else "PARTIALLY_FILLED"

        receipt = OrderReceipt(
            client_order_id=req.client_order_id,
            exchange_order_id=f"PAPER-{self._order_seq:06d}",
            instrument=req.instrument,
            side=req.side,
            requested_qty=abs(float(req.qty)),
            filled_qty=filled_qty,
            avg_price=exec_price,
            fee_usd=fee_usd,
            status=status,
            timestamp_ms=int(time.time() * 1000),
        )
        self.orders_by_cid[req.client_order_id] = receipt
        return receipt

    def cancel_all_orders(self, instrument: str) -> int:
        return 0

    def get_position_qty(self, instrument: str) -> float:
        return float(self.positions.get(instrument, 0.0))

    def mark_to_market_equity(self, instrument: str, mark_price: float) -> float:
        qty = self.positions.get(instrument, 0.0)
        entry = self.entry_prices.get(instrument, mark_price)
        unrealized = qty * (mark_price - entry) if abs(qty) > 1e-12 else 0.0
        return float(self.cash_balance + unrealized)


class BinanceTestnetBackend:
    """
    Cliente aislado para Binance Futures Testnet (https://testnet.binancefuture.com).
    Lee credenciales exclusivamente desde variables de entorno; nunca las expone a bots.
    """

    BASE_URL = "https://testnet.binancefuture.com"

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        timeout: int = 10,
        max_retries: int = 2,
    ) -> None:
        self._api_key = api_key or os.environ.get("BINANCE_TESTNET_API_KEY", "")
        self._api_secret = api_secret or os.environ.get("BINANCE_TESTNET_API_SECRET", "")
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        if not self._api_key or not self._api_secret:
            raise RuntimeError(
                "BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_API_SECRET must be set for testnet mode."
            )

    def __repr__(self) -> str:
        return f"BinanceTestnetBackend(base_url={self.BASE_URL!r}, credentials='***')"

    def _sign_params(self, params: Dict[str, object]) -> str:
        params["timestamp"] = int(time.time() * 1000)
        query = urlencode(params)
        sig = hmac.new(self._api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{query}&signature={sig}"

    def _request(self, method: str, path: str, params: Dict[str, object]) -> Dict[str, object]:
        headers = {"X-MBX-APIKEY": self._api_key}
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                signed_qs = self._sign_params(dict(params))
                url = f"{self.BASE_URL}{path}?{signed_qs}"
                resp = requests.request(method, url, headers=headers, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.25 * (2**attempt))
        raise RuntimeError(f"Binance Testnet request failed after retries: {last_err}")

    def place_order(self, req: OrderRequest, mark_price: float) -> OrderReceipt:
        params: Dict[str, object] = {
            "symbol": req.instrument,
            "side": req.side,
            "type": req.order_type,
            "quantity": f"{abs(req.qty):.4f}",
            "newClientOrderId": req.client_order_id,
        }
        if req.reduce_only:
            params["reduceOnly"] = "true"
        data = self._request("POST", "/fapi/v1/order", params)
        executed = float(data.get("executedQty", 0.0))
        avg_price = float(data.get("avgPrice", mark_price) or mark_price)
        return OrderReceipt(
            client_order_id=str(data.get("clientOrderId", req.client_order_id)),
            exchange_order_id=str(data.get("orderId", "")),
            instrument=req.instrument,
            side=req.side,
            requested_qty=abs(req.qty),
            filled_qty=executed,
            avg_price=avg_price,
            fee_usd=0.0,
            status=str(data.get("status", "NEW")),
            timestamp_ms=int(data.get("updateTime", int(time.time() * 1000))),
            raw_info=data,
        )

    def cancel_all_orders(self, instrument: str) -> int:
        self._request("DELETE", "/fapi/v1/allOpenOrders", {"symbol": instrument})
        return 1

    def get_position_qty(self, instrument: str) -> float:
        data = self._request("GET", "/fapi/v2/positionRisk", {"symbol": instrument})
        if isinstance(data, list):
            for row in data:
                if row.get("symbol") == instrument:
                    return float(row.get("positionAmt", 0.0))
        return 0.0


@dataclass
class AuditRecord:
    timestamp: str
    price: float
    prediction_dir: str
    confidence: float
    jsd: float
    decision_action: str
    risk_action: str
    risk_approved: bool
    blocked_reasons: List[str]
    position_qty: float
    equity: float
    order_status: str = "SHADOW"


class ExecutionEngine:
    """
    Único componente autorizado a enviar órdenes al exchange (Sección 11.3).
    Garantiza idempotencia, reconciliación y cierre de emergencia ante Kill Switch.
    """

    def __init__(self, backend: ExchangeBackend) -> None:
        self.backend = backend
        self.seen_cids: Dict[str, OrderReceipt] = {}
        self.audit_log: List[AuditRecord] = []
        self._seq = 0

    def _next_cid(self, instrument: str, side: str, bar_tag: str) -> str:
        self._seq += 1
        digest = hashlib.sha1(f"{instrument}:{side}:{bar_tag}".encode("utf-8")).hexdigest()[:10]
        return f"ami_{instrument.lower()}_{side.lower()}_{digest}_{self._seq}"

    def execute_verdict(
        self,
        verdict: RiskVerdict,
        proposal: DecisionProposal,
        position: PositionState,
        market: MarketSnapshot,
        bar_tag: str = "",
    ) -> Optional[OrderReceipt]:
        receipt: Optional[OrderReceipt] = None

        if verdict.action == "EMERGENCY_CLOSE" and abs(position.qty) > 1e-9:
            self.backend.cancel_all_orders(position.instrument)
            side = "SELL" if position.qty > 0 else "BUY"
            cid = self._next_cid(position.instrument, side, f"emg_{bar_tag}")
            req = OrderRequest(
                instrument=position.instrument,
                side=side,
                qty=abs(position.qty),
                client_order_id=cid,
                reduce_only=True,
            )
            receipt = self.submit_idempotent(req, market.price)
        elif verdict.approved and verdict.action in ("BUY", "SELL") and abs(verdict.approved_delta_qty) > 1e-9:
            side = "BUY" if verdict.approved_delta_qty > 0 else "SELL"
            cid = self._next_cid(position.instrument, side, bar_tag or proposal.prediction.generated_at)
            req = OrderRequest(
                instrument=position.instrument,
                side=side,
                qty=abs(verdict.approved_delta_qty),
                client_order_id=cid,
            )
            receipt = self.submit_idempotent(req, market.price)

        # Reconcile position from backend
        position.qty = self.backend.get_position_qty(position.instrument)
        position.mark_price = market.price
        if isinstance(self.backend, PaperExchangeBackend):
            position.entry_price = self.backend.entry_prices.get(position.instrument, market.price)
            position.equity = self.backend.mark_to_market_equity(position.instrument, market.price)
            position.peak_equity = max(position.peak_equity, position.equity)

        self.audit_log.append(
            AuditRecord(
                timestamp=proposal.prediction.generated_at,
                price=market.price,
                prediction_dir=proposal.prediction.direction,
                confidence=proposal.confidence,
                jsd=proposal.prediction.epistemic_uncertainty,
                decision_action=proposal.action,
                risk_action=verdict.action,
                risk_approved=verdict.approved,
                blocked_reasons=list(verdict.blocked_reasons),
                position_qty=position.qty,
                equity=position.equity,
                order_status=receipt.status if receipt is not None else "NO_ORDER",
            )
        )
        return receipt

    def submit_idempotent(self, req: OrderRequest, mark_price: float) -> OrderReceipt:
        if req.client_order_id in self.seen_cids:
            prev = self.seen_cids[req.client_order_id]
            return OrderReceipt(
                client_order_id=prev.client_order_id,
                exchange_order_id=prev.exchange_order_id,
                instrument=prev.instrument,
                side=prev.side,
                requested_qty=prev.requested_qty,
                filled_qty=0.0,
                avg_price=prev.avg_price,
                fee_usd=0.0,
                status="DUPLICATE_IGNORED",
                timestamp_ms=prev.timestamp_ms,
            )
        receipt = self.backend.place_order(req, mark_price)
        self.seen_cids[req.client_order_id] = receipt
        return receipt


class ShadowModeRunner:
    """
    Ejecuta Prediction -> Decision -> Risk en modo Shadow (sin enviar órdenes reales)
    y calcula métricas de trazabilidad, bloqueos de riesgo y PnL simulado.
    """

    def __init__(
        self,
        decision_engine: DecisionEngine,
        risk_engine: RiskEngine,
        initial_equity: float = 10_000.0,
        fee_bps: float = 4.0,
        slippage_bps: float = 1.5,
    ) -> None:
        self.decision_engine = decision_engine
        self.risk_engine = risk_engine
        self.initial_equity = float(initial_equity)
        self.fee_bps = float(fee_bps)
        self.slippage_bps = float(slippage_bps)

    def run(
        self,
        predictions: List[PredictionOutput],
        prices: np.ndarray,
        volumes_usd: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        pos = PositionState(
            instrument=predictions[0].instrument if predictions else "BTCUSDT",
            equity=self.initial_equity,
            peak_equity=self.initial_equity,
            mark_price=float(prices[0]) if len(prices) else 0.0,
        )
        audit: List[AuditRecord] = []
        equity_curve: List[float] = []

        for i, pred in enumerate(predictions):
            px = float(prices[i])
            if i > 0 and abs(pos.qty) > 1e-12:
                prev_px = float(prices[i - 1])
                step_pnl = pos.qty * (px - prev_px)
                pos.equity += step_pnl
                pos.daily_pnl += step_pnl
                pos.peak_equity = max(pos.peak_equity, pos.equity)

            pos.mark_price = px
            vol_usd = float(volumes_usd[i]) if volumes_usd is not None else 1_000_000.0
            mkt = MarketSnapshot(
                price=px,
                spread_bps=max(0.5, pred.expected_cost_bps - 2.0 * self.fee_bps - self.slippage_bps),
                volume_usd=vol_usd,
                data_quality=pred.data_quality,
            )

            proposal = self.decision_engine.decide(pred, pos, mkt)
            verdict = self.risk_engine.evaluate(proposal, pos, mkt)

            if verdict.approved and abs(verdict.approved_delta_qty) > 1e-9:
                trade_notional = abs(verdict.approved_delta_qty) * px
                cost = trade_notional * ((self.fee_bps + self.slippage_bps) * 1e-4)
                pos.equity -= cost
                pos.daily_pnl -= cost
                pos.qty = verdict.approved_target_qty
                pos.entry_price = px

            equity_curve.append(pos.equity)
            audit.append(
                AuditRecord(
                    timestamp=pred.generated_at,
                    price=px,
                    prediction_dir=pred.direction,
                    confidence=proposal.confidence,
                    jsd=pred.epistemic_uncertainty,
                    decision_action=proposal.action,
                    risk_action=verdict.action,
                    risk_approved=verdict.approved,
                    blocked_reasons=list(verdict.blocked_reasons),
                    position_qty=pos.qty,
                    equity=pos.equity,
                    order_status="SHADOW",
                )
            )

        eq_arr = np.asarray(equity_curve, dtype=np.float64)
        max_dd = float(np.max((np.maximum.accumulate(eq_arr) - eq_arr) / np.maximum.accumulate(eq_arr))) if len(eq_arr) else 0.0
        net_ret_pct = ((pos.equity - self.initial_equity) / self.initial_equity) * 100.0
        return {
            "final_equity": pos.equity,
            "net_return_pct": net_ret_pct,
            "max_drawdown_pct": max_dd * 100.0,
            "total_bars": len(predictions),
            "blocked_count": sum(1 for a in audit if not a.risk_approved or len(a.blocked_reasons) > 0),
            "kill_switch_triggered": self.risk_engine.kill_switch_active,
            "equity_curve": eq_arr,
            "audit": audit,
        }
