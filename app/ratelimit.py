"""In-memory sliding-window rate limiting.

Two limiters use this class:
* per user id, shared by /ask and /drafts (both can call a model, which costs time on a
  local model and money on a cloud one);
* per username on /auth/token, checked BEFORE the password is verified, so it slows
  password guessing and also stops attackers making the server burn CPU on scrypt.

Why a sliding window: a fixed window ("10 per calendar minute") allows 20 requests in two
seconds across a minute boundary. Keeping each key's recent timestamps avoids that, and
at these limits (tens of requests per key) the memory cost is trivial.

Residual risks (docs/threat_model.md):
* State lives in this process. Several workers or replicas each keep their own counts
  (N workers allow N times the limit), and a restart resets everything. Production would
  use a shared store such as Redis.
* The login limiter is keyed by username, so anyone can lock a known username out of
  logging in for one window by sending wrong passwords. Keying by client IP instead needs
  trusted proxy configuration (X-Forwarded-For can be forged) and is left for deployment.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """Allow at most `max_requests` per `window_s` seconds for each key."""

    # Above this many tracked keys, forget keys with no recent hits. Login keys are
    # attacker-chosen usernames, so without pruning the dict could grow without bound.
    MAX_KEYS = 10_000

    def __init__(
        self,
        max_requests: int,
        window_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0 or window_s <= 0:
            raise ValueError("max_requests and window_s must be positive")
        self.max_requests = max_requests
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        # FastAPI runs sync endpoints in a thread pool, so access must be serialized.
        self._lock = threading.Lock()

    def hit(self, key: str) -> int | None:
        """Record one attempt for `key`.

        Returns None if allowed, otherwise the whole seconds to wait (for Retry-After).
        Rejected attempts are not recorded, so a client that keeps retrying is let back in
        as soon as its oldest accepted request leaves the window.
        """
        with self._lock:
            now = self._clock()
            if len(self._hits) > self.MAX_KEYS:
                self._prune(now)
            window = self._hits.setdefault(key, deque())
            while window and window[0] <= now - self.window_s:
                window.popleft()
            if len(window) >= self.max_requests:
                return max(1, math.ceil(window[0] + self.window_s - now))
            window.append(now)
            return None

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        for key in [k for k, w in self._hits.items() if not w or w[-1] <= cutoff]:
            del self._hits[key]
