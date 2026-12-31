"""Runner de EXP-06: Benchmark de patrones de comunicación (10 a 500 bots)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .contracts import SpecialistReport
from .knowledge_exchange import (
    CommBenchmarkResult,
    reports_to_messages,
    run_async_exchange,
    run_direct_exchange,
    run_hierarchical_exchange,
    run_pubsub_exchange,
    run_shared_memory_exchange,
)


def _synthetic_reports(n_bots: int, n_bars: int = 300, seed: int = 42) -> List[SpecialistReport]:
    rng = np.random.default_rng(seed)
    depts = ["QNT", "MAT", "STA", "MIC", "LIQ", "VOL", "MOM", "PRD", "RSK", "EVO"]
    reports: List[SpecialistReport] = []
    for i in range(n_bots):
        dept = depts[i % len(depts)]
        raw_p = rng.dirichlet([2.0, 2.5, 2.0], size=n_bars)
        reports.append(
            SpecialistReport(
                bot_id=f"{dept}-{i + 1:03d}",
                family=f"dept_{dept.lower()}",
                probs=raw_p,
                expected_return=rng.normal(0.0, 0.002, size=n_bars),
                uncertainty=rng.uniform(0.1, 0.5, size=n_bars),
            )
        )
    return reports


def run_exp06(reports_dir: Optional[Path] = None) -> List[CommBenchmarkResult]:
    scales = [10, 50, 100, 250, 500]
    runners = [
        run_direct_exchange,
        run_async_exchange,
        run_pubsub_exchange,
        run_shared_memory_exchange,
        run_hierarchical_exchange,
    ]
    results: List[CommBenchmarkResult] = []
    for n_bots in scales:
        msgs = reports_to_messages(_synthetic_reports(n_bots=n_bots, n_bars=300))
        for fn in runners:
            results.append(fn(msgs))

    out_dir = reports_dir or (Path(__file__).resolve().parent.parent / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Plot latency by scale
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    patterns = ["direct", "async_queue", "pubsub", "shared_memory", "hierarchical"]
    for pat in patterns:
        xs = [r.n_bots for r in results if r.pattern == pat]
        ys = [r.latency_ms for r in results if r.pattern == pat]
        ax.plot(xs, ys, marker="o", label=pat)
    ax.set_title("AMI EXP-06: Latencia de Coordinación por Patrón (300 barras)")
    ax.set_xlabel("Número de Bots")
    ax.set_ylabel("Latencia (ms)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "exp06_comm_overhead.png", dpi=150)
    plt.close(fig)

    lines = [
        "# AMI EXP-06: Patrones de Comunicación y Coste de Coordinación",
        "",
        "| Bots | Patrón | Latencia (ms) | Bytes Transmitidos | MB |",
        "|---:|---|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.n_bots} | {r.pattern} | {r.latency_ms:.3f} | {r.total_bytes:,} | {r.total_bytes / (1024**2):.2f} |"
        )
    (out_dir / "AMI_EXP06_COMMUNICATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_exp06()
    print(f"EXP-06 completed ({len(res)} runs).")
