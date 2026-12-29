"""In-memory rate limiter for /extract.

Valid because the deployment is a single container (single GPU): counters are
globally consistent without Redis. Fixed 60s windows per identity (API-key
username or IP), plus concurrent-inflight caps that callers release in finally.
"""
import math
import threading
import time


class RateLimiter:
    def __init__(
        self,
        per_minute: int,
        max_concurrent_per_key: int,
        max_queued: int,
        auth_per_minute_ip: int,
        window: float = 60.0,
    ) -> None:
        self.per_minute = per_minute
        self.max_concurrent_per_key = max_concurrent_per_key
        self.max_queued = max_queued
        self.auth_per_minute_ip = auth_per_minute_ip
        self.window = window
        self._lock = threading.Lock()
        self._hits: dict[str, tuple[float, int]] = {}        # identity -> (window_start, count)
        self._auth_hits: dict[str, tuple[float, int]] = {}   # ip -> (window_start, count)
        self._inflight: dict[str, int] = {}                  # identity -> active count
        self._global_inflight = 0

    def _purge(self, now: float) -> None:
        # Bound memory: drop expired windows when dicts grow.
        if len(self._hits) > 512:
            self._hits = {k: v for k, v in self._hits.items() if now - v[0] < self.window}
        if len(self._auth_hits) > 512:
            self._auth_hits = {k: v for k, v in self._auth_hits.items() if now - v[0] < self.window}

    def _check(self, store: dict, key: str, limit: int, now: float) -> tuple[bool, int, int]:
        """Return (allowed, retry_after_sec, remaining) without mutating on deny."""
        start, count = store.get(key, (now, 0))
        if now - start >= self.window:
            start, count = now, 0
        if count >= limit:
            return False, max(1, math.ceil(start + self.window - now)), 0
        store[key] = (start, count + 1)
        return True, 0, limit - count - 1

    def record_auth_failure(self, ip: str) -> tuple[bool, int]:
        """Count a failed-auth attempt from ip; False when the IP is throttled."""
        now = time.monotonic()
        with self._lock:
            self._purge(now)
            allowed, retry_after, _ = self._check(self._auth_hits, ip, self.auth_per_minute_ip, now)
            return allowed, retry_after

    def admit(self, identity: str) -> tuple[bool, int, int]:
        """Admit one extraction for identity. Returns (allowed, retry_after, remaining_rate)."""
        now = time.monotonic()
        with self._lock:
            self._purge(now)
            if self._global_inflight >= self.max_queued:
                return False, 30, 0
            if self._inflight.get(identity, 0) >= self.max_concurrent_per_key:
                return False, 30, 0
            allowed, retry_after, remaining = self._check(self._hits, identity, self.per_minute, now)
            if not allowed:
                return False, retry_after, 0
            self._inflight[identity] = self._inflight.get(identity, 0) + 1
            self._global_inflight += 1
            return True, 0, remaining

    def release(self, identity: str) -> None:
        with self._lock:
            if self._inflight.get(identity, 0) > 1:
                self._inflight[identity] -= 1
            else:
                self._inflight.pop(identity, None)
            self._global_inflight = max(0, self._global_inflight - 1)
