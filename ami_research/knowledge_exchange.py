"""EXP-06: Knowledge Exchange — patrones de comunicación y coste de coordinación."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np

from .contracts import SpecialistReport, normalize_probs


@dataclass
class KnowledgeMessage:
    """Mensaje tipado en el Knowledge Exchange (Sección 4.1)."""

    sender_id: str
    department: str
    topic: str
    probs: np.ndarray  # (N, 3)
    expected_return: np.ndarray  # (N,)
    uncertainty: np.ndarray  # (N,)
    payload_bytes: int = 0

    def __post_init__(self) -> None:
        if self.payload_bytes == 0:
            self.payload_bytes = (
                self.probs.nbytes
                + self.expected_return.nbytes
                + self.uncertainty.nbytes
                + len(self.sender_id.encode("utf-8"))
                + len(self.topic.encode("utf-8"))
            )


def reports_to_messages(reports: List[SpecialistReport]) -> List[KnowledgeMessage]:
    msgs: List[KnowledgeMessage] = []
    for r in reports:
        dept = r.bot_id.split("-")[0] if "-" in r.bot_id else r.family.upper()
        msgs.append(
            KnowledgeMessage(
                sender_id=r.bot_id,
                department=dept,
                topic=f"forecast.{dept}",
                probs=r.probs,
                expected_return=r.expected_return,
                uncertainty=r.uncertainty,
            )
        )
    return msgs


@dataclass
class CommBenchmarkResult:
    pattern: str
    n_bots: int
    n_bars: int
    latency_ms: float
    total_bytes: int
    aggregated_probs: np.ndarray


def run_direct_exchange(messages: List[KnowledgeMessage]) -> CommBenchmarkResult:
    """1. Comunicación directa punto-a-punto (serialización JSON/dict por mensaje)."""
    t0 = time.perf_counter()
    total_bytes = 0
    acc = None
    for m in messages:
        # Simulate explicit message serialization + copy to aggregator
        raw = json.dumps(
            {
                "id": m.sender_id,
                "p": m.probs.tolist(),
                "r": m.expected_return.tolist(),
            }
        ).encode("utf-8")
        total_bytes += len(raw)
        parsed = json.loads(raw.decode("utf-8"))
        arr = np.asarray(parsed["p"], dtype=np.float64)
        acc = arr if acc is None else (acc + arr)
    agg = normalize_probs(acc / max(len(messages), 1))
    dt = (time.perf_counter() - t0) * 1000.0
    return CommBenchmarkResult("direct", len(messages), agg.shape[0], dt, total_bytes, agg)


async def _async_exchange_coro(messages: List[KnowledgeMessage]) -> CommBenchmarkResult:
    t0 = time.perf_counter()
    queue: asyncio.Queue[KnowledgeMessage] = asyncio.Queue()
    for m in messages:
        await queue.put(m)

    total_bytes = 0
    acc = None
    count = 0
    while not queue.empty():
        m = await queue.get()
        total_bytes += m.payload_bytes
        p = m.probs.copy()
        acc = p if acc is None else (acc + p)
        count += 1
        queue.task_done()
    agg = normalize_probs(acc / max(count, 1))
    dt = (time.perf_counter() - t0) * 1000.0
    return CommBenchmarkResult("async_queue", len(messages), agg.shape[0], dt, total_bytes, agg)


def run_async_exchange(messages: List[KnowledgeMessage]) -> CommBenchmarkResult:
    """2. Comunicación asíncrona mediante cola asyncio."""
    return asyncio.run(_async_exchange_coro(messages))


class PubSubBus:
    """3. Bus Pub/Sub por tópicos departamentales."""

    def __init__(self) -> None:
        self._subs: Dict[str, List[Callable[[KnowledgeMessage], None]]] = {}
        self.total_bytes = 0

    def subscribe(self, topic: str, handler: Callable[[KnowledgeMessage], None]) -> None:
        self._subs.setdefault(topic, []).append(handler)

    def publish(self, msg: KnowledgeMessage) -> None:
        for handler in self._subs.get(msg.topic, []):
            self.total_bytes += msg.payload_bytes
            handler(msg)
        for handler in self._subs.get("*", []):
            self.total_bytes += msg.payload_bytes
            handler(msg)


def run_pubsub_exchange(messages: List[KnowledgeMessage]) -> CommBenchmarkResult:
    t0 = time.perf_counter()
    bus = PubSubBus()
    received: List[np.ndarray] = []
    bus.subscribe("*", lambda m: received.append(m.probs))
    for m in messages:
        bus.publish(m)
    agg = normalize_probs(np.mean(np.stack(received, axis=0), axis=0))
    dt = (time.perf_counter() - t0) * 1000.0
    return CommBenchmarkResult("pubsub", len(messages), agg.shape[0], dt, bus.total_bytes, agg)


def run_shared_memory_exchange(messages: List[KnowledgeMessage]) -> CommBenchmarkResult:
    """4. Memoria compartida zero-copy (bloque contiguo NumPy preasignado)."""
    t0 = time.perf_counter()
    m_count = len(messages)
    n_bars = messages[0].probs.shape[0]
    shared_probs = np.empty((m_count, n_bars, 3), dtype=np.float64)
    for idx, m in enumerate(messages):
        shared_probs[idx] = m.probs
    agg = normalize_probs(np.mean(shared_probs, axis=0))
    # Only metadata header overhead + shared buffer footprint
    total_bytes = shared_probs.nbytes + m_count * 64
    dt = (time.perf_counter() - t0) * 1000.0
    return CommBenchmarkResult("shared_memory", m_count, n_bars, dt, total_bytes, agg)


def run_hierarchical_exchange(messages: List[KnowledgeMessage]) -> CommBenchmarkResult:
    """5. Comunicación jerárquica: bots -> agregador departamental -> colectivo global."""
    t0 = time.perf_counter()
    by_dept: Dict[str, List[KnowledgeMessage]] = {}
    total_bytes = 0
    for m in messages:
        by_dept.setdefault(m.department, []).append(m)
        total_bytes += m.payload_bytes

    dept_means: List[np.ndarray] = []
    for dept_msgs in by_dept.values():
        dept_arr = np.mean(np.stack([dm.probs for dm in dept_msgs], axis=0), axis=0)
        dept_means.append(dept_arr)
        total_bytes += dept_arr.nbytes  # Level-2 summary message

    agg = normalize_probs(np.mean(np.stack(dept_means, axis=0), axis=0))
    dt = (time.perf_counter() - t0) * 1000.0
    return CommBenchmarkResult("hierarchical", len(messages), agg.shape[0], dt, total_bytes, agg)
