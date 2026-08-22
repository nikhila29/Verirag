"""Lightweight in-process observability for the query pipeline."""
import statistics
import threading
import time
from collections import deque
from typing import Optional


class MetricsRegistry:
    def __init__(self, max_records: int = 500):
        self._lock = threading.Lock()
        self._records: deque[dict] = deque(maxlen=max_records)

    def record(
        self,
        question: str,
        gated: bool,
        faithfulness: float,
        retrieval_confidence: float,
        verdict: str,
        mode: str,
        timings: dict[str, float],
    ) -> None:
        with self._lock:
            self._records.append(
                {
                    "ts": time.time(),
                    "question": question[:120],
                    "gated": gated,
                    "faithfulness": faithfulness,
                    "retrieval_confidence": retrieval_confidence,
                    "verdict": verdict,
                    "mode": mode,
                    **timings,
                }
            )

    def snapshot(self) -> dict:
        with self._lock:
            records = list(self._records)
        answered = [r for r in records if not r["gated"]]
        latencies = [r["total_ms"] for r in records]

        def _avg(values: list[float]) -> Optional[float]:
            return round(statistics.mean(values), 4) if values else None

        p95: Optional[float] = None
        if latencies:
            ordered = sorted(latencies)
            p95 = round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 2)

        return {
            "total_queries": len(records),
            "gated_queries": sum(1 for r in records if r["gated"]),
            "avg_faithfulness": _avg([r["faithfulness"] for r in answered]),
            "avg_retrieval_confidence": _avg([r["retrieval_confidence"] for r in records]),
            "avg_latency_ms": _avg(latencies),
            "p95_latency_ms": p95,
            "recent": records[-50:][::-1],
        }
