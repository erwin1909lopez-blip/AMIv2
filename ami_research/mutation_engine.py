"""EXP-04: Mutation Engine no neuronal con DSL/AST restringido y ejecución en sandbox."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .contracts import SpecialistReport, directional_ic, multiclass_brier_score
from .data_intelligence import FEATURE_COLS
from .specialists import _gaussian_to_3class

UNARY_OPS = ("neg", "abs", "tanh", "sqrt_abs", "sign")
BINARY_OPS = ("add", "sub", "mul", "safe_div")
MUTATION_TYPES = ("parametric", "operational", "structural", "compositional")


@dataclass
class ASTNode:
    kind: str  # "feature" | "const" | "unary" | "binary"
    value: object  # str for feature/op, float for const
    left: Optional["ASTNode"] = None
    right: Optional["ASTNode"] = None

    def depth(self) -> int:
        if self.kind in ("feature", "const"):
            return 1
        if self.kind == "unary" and self.left is not None:
            return 1 + self.left.depth()
        l_d = self.left.depth() if self.left is not None else 0
        r_d = self.right.depth() if self.right is not None else 0
        return 1 + max(l_d, r_d)

    def size(self) -> int:
        s = 1
        if self.left is not None:
            s += self.left.size()
        if self.right is not None:
            s += self.right.size()
        return s

    def to_expr(self) -> str:
        if self.kind == "feature":
            return str(self.value)
        if self.kind == "const":
            return f"{float(self.value):.3f}"
        if self.kind == "unary" and self.left is not None:
            return f"{self.value}({self.left.to_expr()})"
        if self.kind == "binary" and self.left is not None and self.right is not None:
            return f"{self.value}({self.left.to_expr()}, {self.right.to_expr()})"
        return "0.0"

    def evaluate(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        if self.kind == "feature":
            col = str(self.value)
            if col not in df.columns:
                raise ValueError(f"Unknown feature: {col}")
            return df[col].to_numpy(dtype=np.float64)
        if self.kind == "const":
            return np.full(n, float(self.value), dtype=np.float64)
        if self.kind == "unary" and self.left is not None:
            x = self.left.evaluate(df)
            op = str(self.value)
            if op == "neg":
                return -x
            if op == "abs":
                return np.abs(x)
            if op == "tanh":
                return np.tanh(x)
            if op == "sqrt_abs":
                return np.sqrt(np.abs(x))
            if op == "sign":
                return np.sign(x)
            raise ValueError(f"Unsupported unary op: {op}")
        if self.kind == "binary" and self.left is not None and self.right is not None:
            a = self.left.evaluate(df)
            b = self.right.evaluate(df)
            op = str(self.value)
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            if op == "safe_div":
                denom = np.where(np.abs(b) < 1e-6, 1.0, b)
                return a / denom
            raise ValueError(f"Unsupported binary op: {op}")
        raise ValueError(f"Invalid AST node: {self.kind}")


def _collect_nodes(node: ASTNode) -> List[ASTNode]:
    nodes = [node]
    if node.left is not None:
        nodes.extend(_collect_nodes(node.left))
    if node.right is not None:
        nodes.extend(_collect_nodes(node.right))
    return nodes


def random_ast(rng: np.random.Generator, max_depth: int = 3) -> ASTNode:
    if max_depth <= 1 or rng.random() < 0.35:
        if rng.random() < 0.75:
            return ASTNode("feature", str(rng.choice(FEATURE_COLS)))
        return ASTNode("const", float(np.round(rng.uniform(-2.0, 2.0), 3)))
    if rng.random() < 0.35:
        return ASTNode("unary", str(rng.choice(UNARY_OPS)), left=random_ast(rng, max_depth - 1))
    return ASTNode(
        "binary",
        str(rng.choice(BINARY_OPS)),
        left=random_ast(rng, max_depth - 1),
        right=random_ast(rng, max_depth - 1),
    )


class MutationEngine:
    """
    Controlled AST Mutation Engine supporting:
      - parametric
      - operational
      - structural
      - compositional
    with strict depth/size bounds and sandbox validation.
    """

    def __init__(
        self,
        max_depth: int = 5,
        max_nodes: int = 25,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.rng = np.random.default_rng(seed)

    def mutate(
        self,
        parent: ASTNode,
        mutation_type: Optional[str] = None,
        partner: Optional[ASTNode] = None,
    ) -> Tuple[ASTNode, str]:
        m_type = mutation_type or str(self.rng.choice(MUTATION_TYPES))
        child = copy.deepcopy(parent)

        if m_type == "parametric":
            nodes = [n for n in _collect_nodes(child) if n.kind == "const"]
            if nodes:
                target = nodes[int(self.rng.integers(0, len(nodes)))]
                target.value = float(target.value) * self.rng.normal(1.0, 0.25) + self.rng.normal(0.0, 0.15)
            else:
                # Wrap with a scaled constant multiply
                child = ASTNode("binary", "mul", child, ASTNode("const", float(self.rng.uniform(0.5, 1.5))))

        elif m_type == "operational":
            unary_nodes = [n for n in _collect_nodes(child) if n.kind == "unary"]
            binary_nodes = [n for n in _collect_nodes(child) if n.kind == "binary"]
            if unary_nodes and (not binary_nodes or self.rng.random() < 0.5):
                target = unary_nodes[int(self.rng.integers(0, len(unary_nodes)))]
                target.value = str(self.rng.choice(UNARY_OPS))
            elif binary_nodes:
                target = binary_nodes[int(self.rng.integers(0, len(binary_nodes)))]
                target.value = str(self.rng.choice(BINARY_OPS))
            else:
                child = ASTNode("unary", str(self.rng.choice(UNARY_OPS)), left=child)

        elif m_type == "structural":
            nodes = _collect_nodes(child)
            if len(nodes) > 1 and self.rng.random() < 0.5:
                target = nodes[int(self.rng.integers(1, len(nodes)))]
                replacement = random_ast(self.rng, max_depth=2)
                target.kind = replacement.kind
                target.value = replacement.value
                target.left = replacement.left
                target.right = replacement.right
            else:
                child = ASTNode("unary", str(self.rng.choice(UNARY_OPS)), left=child)

        elif m_type == "compositional":
            other = copy.deepcopy(partner) if partner is not None else random_ast(self.rng, max_depth=2)
            op = str(self.rng.choice(["add", "sub", "mul"]))
            child = ASTNode("binary", op, left=child, right=other)

        else:
            raise ValueError(f"Unknown mutation_type: {m_type}")

        return child, m_type


@dataclass
class MutationEvalResult:
    valid: bool
    reason: str
    expr: str
    mutation_type: str
    brier_val: float
    ic_val: float
    elapsed_ms: float
    signal_val: Optional[np.ndarray] = field(default=None, repr=False)


class SandboxEvaluator:
    """Isolated sandbox for validating and scoring mutated AST candidates without network/secrets."""

    def __init__(
        self,
        max_depth: int = 5,
        max_nodes: int = 25,
        min_std: float = 1e-7,
    ) -> None:
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.min_std = min_std

    def evaluate_candidate(
        self,
        node: ASTNode,
        mutation_type: str,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
    ) -> MutationEvalResult:
        t0 = time.perf_counter()
        expr = node.to_expr()

        if node.depth() > self.max_depth or node.size() > self.max_nodes:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MutationEvalResult(False, "complexity_limit", expr, mutation_type, 1.0, 0.0, elapsed)

        try:
            sig_train = node.evaluate(train_df)
            sig_val = node.evaluate(val_df)
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MutationEvalResult(False, f"eval_error:{type(exc).__name__}", expr, mutation_type, 1.0, 0.0, elapsed)

        if not (np.all(np.isfinite(sig_train)) and np.all(np.isfinite(sig_val))):
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MutationEvalResult(False, "non_finite", expr, mutation_type, 1.0, 0.0, elapsed)

        if np.std(sig_train) < self.min_std or np.std(sig_val) < self.min_std:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MutationEvalResult(False, "degenerate_constant", expr, mutation_type, 1.0, 0.0, elapsed)

        # Fit causal scalar gain on train_df only
        y_train = train_df["target_ret"].to_numpy(dtype=np.float64)
        denom = float(np.sum(sig_train**2)) + 1e-8
        gain = float(np.clip(np.sum(sig_train * y_train) / denom, -0.01, 0.01))
        deadband = float(np.quantile(np.abs(y_train), 0.33))

        mu_val = sig_val * gain
        sigma_val = np.maximum(val_df["vol_12"].to_numpy(dtype=np.float64) * 0.80, 0.0007)
        probs_val = _gaussian_to_3class(mu_val, sigma_val, deadband)

        y_cls_val = val_df["target_cls"].to_numpy(dtype=np.int64)
        y_ret_val = val_df["target_ret"].to_numpy(dtype=np.float64)
        brier = multiclass_brier_score(y_cls_val, probs_val)
        ic = directional_ic(mu_val, y_ret_val)
        elapsed = (time.perf_counter() - t0) * 1000.0

        return MutationEvalResult(True, "ok", expr, mutation_type, brier, ic, elapsed, signal_val=mu_val)


def compute_population_diversity(signals: List[np.ndarray]) -> float:
    """Diversity = 1 - mean off-diagonal |correlation| among valid candidate signals."""
    if len(signals) < 2:
        return 0.0
    mat = np.column_stack(signals)
    corr = np.nan_to_num(np.corrcoef(mat, rowvar=False), nan=0.0)
    m = corr.shape[0]
    mask = ~np.eye(m, dtype=bool)
    return float(max(0.0, 1.0 - np.mean(np.abs(corr[mask]))))


def run_evolution_experiment(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_generations: int = 5,
    pop_size: int = 12,
    seed: int = 42,
) -> Dict[str, object]:
    """Run EXP-04 evolutionary loop and return metrics (invalid rate, diversity, best Brier/IC)."""
    engine = MutationEngine(seed=seed)
    sandbox = SandboxEvaluator()
    rng = np.random.default_rng(seed)

    # Seed initial population with non-neuronal building blocks
    population: List[ASTNode] = [
        ASTNode("binary", "sub", ASTNode("feature", "ret_3"), ASTNode("feature", "zscore_20")),
        ASTNode("unary", "tanh", ASTNode("feature", "ema_diff_12_48")),
        ASTNode("binary", "mul", ASTNode("feature", "ret_1"), ASTNode("feature", "vol_ratio")),
        *[random_ast(rng, max_depth=3) for _ in range(pop_size - 3)],
    ]

    total_attempts = 0
    invalid_attempts = 0
    history: List[Dict[str, object]] = []
    best_overall: Optional[MutationEvalResult] = None
    best_node: Optional[ASTNode] = None

    for gen in range(n_generations):
        evals: List[Tuple[ASTNode, MutationEvalResult]] = []
        for idx, node in enumerate(population):
            m_type = "seed" if gen == 0 else MUTATION_TYPES[idx % len(MUTATION_TYPES)]
            res = sandbox.evaluate_candidate(node, m_type, train_df, val_df)
            total_attempts += 1
            if not res.valid:
                invalid_attempts += 1
            else:
                evals.append((node, res))

        evals.sort(key=lambda pair: pair[1].brier_val)
        valid_signals = [r.signal_val for _, r in evals if r.signal_val is not None]
        diversity = compute_population_diversity(valid_signals)
        best_gen = evals[0][1] if evals else None

        if best_gen is not None and (best_overall is None or best_gen.brier_val < best_overall.brier_val):
            best_overall = best_gen
            best_node = evals[0][0]

        history.append(
            {
                "generation": gen,
                "valid_count": len(evals),
                "diversity": diversity,
                "best_brier": best_gen.brier_val if best_gen else 1.0,
                "best_ic": best_gen.ic_val if best_gen else 0.0,
            }
        )

        # Next generation: keep top 4 elites, mutate the rest
        elites = [n for n, _ in evals[:4]] if evals else [random_ast(rng, 2)]
        next_pop: List[ASTNode] = list(elites)
        while len(next_pop) < pop_size:
            p1 = elites[int(rng.integers(0, len(elites)))]
            p2 = elites[int(rng.integers(0, len(elites)))]
            child, _ = engine.mutate(p1, partner=p2)
            next_pop.append(child)
        population = next_pop

    invalid_rate = float(invalid_attempts / max(1, total_attempts))
    return {
        "total_attempts": total_attempts,
        "invalid_attempts": invalid_attempts,
        "invalid_rate": invalid_rate,
        "best_brier": best_overall.brier_val if best_overall else 1.0,
        "best_ic": best_overall.ic_val if best_overall else 0.0,
        "best_expr": best_overall.expr if best_overall else "",
        "best_node": best_node,
        "final_diversity": history[-1]["diversity"] if history else 0.0,
        "history": history,
    }
