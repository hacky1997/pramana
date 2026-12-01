"""Per-caller token-bucket rate limit.

DECISION: in-process state - correct for a single instance (the target deployment).
Running several replicas would need a shared store (e.g. Redis) instead.
"""

from __future__ import annotations

import math
import threading
import time

from fastapi import HTTPException

from legal_rag.obs.metrics import HTTP_REJECTS


class TokenBucket:
    def __init__(self, per_minute: int, burst: int, max_keys: int = 10_000) -> None:
        self.rate = per_minute / 60.0
        self.capacity = float(burst)
        self.max_keys = max_keys
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)
        self._lock = threading.Lock()

    def take(self, key: str, now: float | None = None) -> float:
        """Consume one token. Returns 0 if allowed, else seconds to wait."""
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                self._evict(now)
                return 0.0
            self._buckets[key] = (tokens, now)
            return (1.0 - tokens) / self.rate

    def _evict(self, now: float) -> None:
        if len(self._buckets) <= self.max_keys:
            return
        full_after = self.capacity / self.rate
        for k in [k for k, (_, ts) in self._buckets.items() if now - ts > full_after]:
            del self._buckets[k]

    def check(self, key: str) -> None:
        wait = self.take(key)
        if wait > 0:
            HTTP_REJECTS.labels("rate_limit").inc()
            raise HTTPException(
                status_code=429, detail="Rate limit exceeded", headers={"Retry-After": str(math.ceil(wait))}
            )
