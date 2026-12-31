"""Etapa G (Sección 11.2): Decision Engine y Risk Engine independiente con Kill Switch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .prediction_engine import PredictionOutput


@dataclass
class PositionState:
    """Estado actual de posición y cuenta."""

    instrument: str = "BTCUSDT"
    qty: float = 0.0  # >0 long, <0 short, 0 flat
    entry_price: float = 0.0
    mark_price: float = 0.0
    equity: float = 10_000.0
    peak_equity: float = 10_000.0
    daily_pnl: float = 0.0
    unrealized_pnl: float = 0.0

    @property
    def notional_usd(self) -> float:
        return abs(self.qty) * self.mark_price

    @property
    def leverage(self) -> float:
        if self.equity <= 0.0:
            return 999.0
        return self.notional_usd / self.equity

    @property
    def drawdown_pct(self) -> float:
        if self.peak_equity <= 0.0:
            return 0.0
        return max(0.0, (self.peak_equity - self.equity) / self.peak_equity)


@dataclass
class MarketSnapshot:
    """Instantánea de microestructura y liquidez para decisión y riesgo."""

    price: float
    spread_bps: float = 1.5
    volume_usd: float = 1_000_000.0
    funding_rate_bps: float = 0.5
    data_quality: float = 1.0


@dataclass
class DecisionProposal:
    """Salida del Decision Engine antes de la validación del Risk Engine."""

    action: str  # "BUY" | "SELL" | "HOLD" | "ABSTAIN"
    side: str  # "BUY" | "SELL" | "NONE"
    target_qty: float
    delta_qty: float
    target_notional_usd: float
    confidence: float
    expected_edge_bps: float
    expected_cost_bps: float
    net_edge_bps: float
    reason: str
    prediction: PredictionOutput


@dataclass
class RiskVerdict:
    """Veredicto vinculante del Risk Engine independiente."""

    approved: bool
    action: str  # "BUY" | "SELL" | "HOLD" | "ABSTAIN" | "EMERGENCY_CLOSE"
    approved_delta_qty: float
    approved_target_qty: float
    blocked_reasons: List[str] = field(default_factory=list)
    kill_switch_triggered: bool = False
    risk_metrics: Dict[str, float] = field(default_factory=dict)


class DecisionEngine:
    """
    Combina pronósticos calibrados con costes (spread, slippage, comisiones, funding),
    liquidez y posición actual para emitir BUY, SELL, HOLD o ABSTAIN.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.38,
        min_net_edge_bps: float = 1.0,
        min_data_quality: float = 0.70,
        base_notional_usd: float = 1_000.0,
        max_notional_usd: float = 5_000.0,
        target_vol: float = 0.004,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.min_net_edge_bps = float(min_net_edge_bps)
        self.min_data_quality = float(min_data_quality)
        self.base_notional_usd = float(base_notional_usd)
        self.max_notional_usd = float(max_notional_usd)
        self.target_vol = float(target_vol)

    def decide(
        self,
        pred: PredictionOutput,
        position: PositionState,
        market: MarketSnapshot,
    ) -> DecisionProposal:
        p_down, p_flat, p_up = float(pred.probs[0]), float(pred.probs[1]), float(pred.probs[2])
        eff_quality = min(float(pred.data_quality), float(market.data_quality))
        total_cost_bps = float(pred.expected_cost_bps + abs(market.funding_rate_bps) + max(0.0, market.spread_bps - 1.5))

        if eff_quality < self.min_data_quality:
            return DecisionProposal(
                action="ABSTAIN",
                side="NONE",
                target_qty=position.qty,
                delta_qty=0.0,
                target_notional_usd=position.notional_usd,
                confidence=max(p_down, p_flat, p_up),
                expected_edge_bps=0.0,
                expected_cost_bps=total_cost_bps,
                net_edge_bps=-total_cost_bps,
                reason=f"low_data_quality:{eff_quality:.2f}",
                prediction=pred,
            )

        if not pred.consensus_passed:
            return DecisionProposal(
                action="ABSTAIN",
                side="NONE",
                target_qty=0.0,
                delta_qty=-position.qty,
                target_notional_usd=0.0,
                confidence=max(p_down, p_flat, p_up),
                expected_edge_bps=0.0,
                expected_cost_bps=total_cost_bps,
                net_edge_bps=-total_cost_bps,
                reason=f"consensus_gate_blocked:jsd={pred.epistemic_uncertainty:.4f}",
                prediction=pred,
            )

        # Directional edge in bps
        dir_sign = 0
        conf = p_flat
        if p_up > p_down and p_up >= self.confidence_threshold:
            dir_sign = 1
            conf = p_up
        elif p_down > p_up and p_down >= self.confidence_threshold:
            dir_sign = -1
            conf = p_down

        expected_edge_bps = abs(pred.expected_return) * 1e4
        # If expected_return magnitude is tiny due to shrinkage, supplement with prob edge * vol
        if expected_edge_bps < 1e-3 and dir_sign != 0:
            expected_edge_bps = abs(p_up - p_down) * pred.volatility * 1e4

        net_edge_bps = expected_edge_bps - total_cost_bps

        if dir_sign == 0:
            return DecisionProposal(
                action="HOLD" if abs(position.qty) < 1e-9 else "ABSTAIN",
                side="NONE",
                target_qty=position.qty,
                delta_qty=0.0,
                target_notional_usd=position.notional_usd,
                confidence=conf,
                expected_edge_bps=expected_edge_bps,
                expected_cost_bps=total_cost_bps,
                net_edge_bps=net_edge_bps,
                reason="below_confidence_threshold",
                prediction=pred,
            )

        if net_edge_bps < self.min_net_edge_bps:
            return DecisionProposal(
                action="ABSTAIN",
                side="NONE",
                target_qty=position.qty,
                delta_qty=0.0,
                target_notional_usd=position.notional_usd,
                confidence=conf,
                expected_edge_bps=expected_edge_bps,
                expected_cost_bps=total_cost_bps,
                net_edge_bps=net_edge_bps,
                reason=f"insufficient_net_edge:{net_edge_bps:.2f}bps",
                prediction=pred,
            )

        # Volatility-targeted sizing
        vol_scale = np.clip(self.target_vol / max(pred.volatility, 1e-4), 0.25, 2.0)
        conf_scale = np.clip((conf - self.confidence_threshold) / max(1.0 - self.confidence_threshold, 0.1), 0.2, 1.5)
        target_notional = float(np.clip(self.base_notional_usd * vol_scale * conf_scale, 0.0, self.max_notional_usd))
        price = max(market.price, 1e-8)
        target_qty = float(dir_sign * (target_notional / price))
        delta_qty = target_qty - position.qty

        if abs(delta_qty) * price < 10.0:  # dust threshold
            return DecisionProposal(
                action="HOLD",
                side="NONE",
                target_qty=position.qty,
                delta_qty=0.0,
                target_notional_usd=position.notional_usd,
                confidence=conf,
                expected_edge_bps=expected_edge_bps,
                expected_cost_bps=total_cost_bps,
                net_edge_bps=net_edge_bps,
                reason="position_already_aligned",
                prediction=pred,
            )

        side = "BUY" if delta_qty > 0 else "SELL"
        return DecisionProposal(
            action=side,
            side=side,
            target_qty=target_qty,
            delta_qty=delta_qty,
            target_notional_usd=target_notional,
            confidence=conf,
            expected_edge_bps=expected_edge_bps,
            expected_cost_bps=total_cost_bps,
            net_edge_bps=net_edge_bps,
            reason="signal_and_edge_validated",
            prediction=pred,
        )


class RiskEngine:
    """
    Motor de riesgo independiente (Sección 11.2):
    puede bloquear decisiones incluso con alta confianza predictiva y activar Kill Switch.
    """

    def __init__(
        self,
        max_exposure_usd: float = 10_000.0,
        max_leverage: float = 2.0,
        max_drawdown_pct: float = 0.10,
        max_daily_loss_pct: float = 0.04,
        max_spread_bps: float = 15.0,
        min_data_quality: float = 0.70,
        min_liquidity_usd: float = 50_000.0,
    ) -> None:
        self.max_exposure_usd = float(max_exposure_usd)
        self.max_leverage = float(max_leverage)
        self.max_drawdown_pct = float(max_drawdown_pct)
        self.max_daily_loss_pct = float(max_daily_loss_pct)
        self.max_spread_bps = float(max_spread_bps)
        self.min_data_quality = float(min_data_quality)
        self.min_liquidity_usd = float(min_liquidity_usd)

        self.kill_switch_active: bool = False
        self.kill_switch_reason: Optional[str] = None

    def trigger_kill_switch(self, reason: str) -> None:
        self.kill_switch_active = True
        self.kill_switch_reason = reason

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False
        self.kill_switch_reason = None

    def evaluate(
        self,
        proposal: DecisionProposal,
        position: PositionState,
        market: MarketSnapshot,
    ) -> RiskVerdict:
        blocked: List[str] = []
        price = max(market.price, 1e-8)
        dd_pct = position.drawdown_pct
        daily_loss_pct = max(0.0, -position.daily_pnl / max(position.equity, 1.0))

        # 1. Drawdown breach auto-triggers independent kill switch
        if dd_pct >= self.max_drawdown_pct and not self.kill_switch_active:
            self.trigger_kill_switch(f"max_drawdown_breached:{dd_pct:.4f}")

        if self.kill_switch_active:
            blocked.append(f"kill_switch_active:{self.kill_switch_reason}")
            if abs(position.qty) > 1e-9:
                return RiskVerdict(
                    approved=True,
                    action="EMERGENCY_CLOSE",
                    approved_delta_qty=-position.qty,
                    approved_target_qty=0.0,
                    blocked_reasons=blocked,
                    kill_switch_triggered=True,
                    risk_metrics={"drawdown_pct": dd_pct, "daily_loss_pct": daily_loss_pct, "leverage": position.leverage},
                )
            return RiskVerdict(
                approved=False,
                action="ABSTAIN",
                approved_delta_qty=0.0,
                approved_target_qty=0.0,
                blocked_reasons=blocked,
                kill_switch_triggered=True,
                risk_metrics={"drawdown_pct": dd_pct, "daily_loss_pct": daily_loss_pct, "leverage": position.leverage},
            )

        # If proposal is HOLD or ABSTAIN with no trade, approve no-op unless reducing
        if proposal.action in ("HOLD", "ABSTAIN") and abs(proposal.delta_qty) < 1e-9:
            return RiskVerdict(
                approved=True,
                action=proposal.action,
                approved_delta_qty=0.0,
                approved_target_qty=position.qty,
                blocked_reasons=[],
                kill_switch_triggered=False,
                risk_metrics={"drawdown_pct": dd_pct, "daily_loss_pct": daily_loss_pct, "leverage": position.leverage},
            )

        # 2. Data quality & market microstructure checks
        eff_quality = min(proposal.prediction.data_quality, market.data_quality)
        if eff_quality < self.min_data_quality:
            blocked.append(f"data_quality_below_min:{eff_quality:.2f}")
        if market.spread_bps > self.max_spread_bps:
            blocked.append(f"spread_too_wide:{market.spread_bps:.2f}bps")
        if market.volume_usd < self.min_liquidity_usd:
            blocked.append(f"low_liquidity:{market.volume_usd:.0f}")
        if daily_loss_pct >= self.max_daily_loss_pct:
            blocked.append(f"daily_loss_limit_reached:{daily_loss_pct:.4f}")

        # Allow risk-reducing trades even if daily loss limit is hit, but block risk-increasing trades
        is_risk_reducing = abs(proposal.target_qty) < abs(position.qty)
        if blocked and not is_risk_reducing:
            return RiskVerdict(
                approved=False,
                action="ABSTAIN",
                approved_delta_qty=0.0,
                approved_target_qty=position.qty,
                blocked_reasons=blocked,
                kill_switch_triggered=False,
                risk_metrics={"drawdown_pct": dd_pct, "daily_loss_pct": daily_loss_pct, "leverage": position.leverage},
            )

        # 3. Exposure & leverage clipping
        max_notional_by_lev = max(0.0, position.equity * self.max_leverage)
        hard_cap_usd = min(self.max_exposure_usd, max_notional_by_lev)
        proposed_notional = abs(proposal.target_qty) * price

        approved_target_qty = proposal.target_qty
        if proposed_notional > hard_cap_usd and hard_cap_usd > 0.0:
            scale = hard_cap_usd / proposed_notional
            approved_target_qty = proposal.target_qty * scale
        elif hard_cap_usd <= 0.0:
            approved_target_qty = 0.0

        approved_delta_qty = approved_target_qty - position.qty
        if abs(approved_delta_qty) * price < 10.0:
            return RiskVerdict(
                approved=True,
                action="HOLD",
                approved_delta_qty=0.0,
                approved_target_qty=position.qty,
                blocked_reasons=blocked,
                kill_switch_triggered=False,
                risk_metrics={"drawdown_pct": dd_pct, "daily_loss_pct": daily_loss_pct, "leverage": position.leverage},
            )

        final_action = "BUY" if approved_delta_qty > 0 else "SELL"
        return RiskVerdict(
            approved=True,
            action=final_action,
            approved_delta_qty=approved_delta_qty,
            approved_target_qty=approved_target_qty,
            blocked_reasons=blocked,
            kill_switch_triggered=False,
            risk_metrics={
                "drawdown_pct": dd_pct,
                "daily_loss_pct": daily_loss_pct,
                "leverage": (abs(approved_target_qty) * price) / max(position.equity, 1.0),
            },
        )
