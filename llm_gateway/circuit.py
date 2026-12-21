"""Circuit breaker: stop hammering a failing provider, probe to recover.

States: CLOSED (normal) -> OPEN after ``failure_threshold`` consecutive
failures (calls rejected fast for ``recovery_timeout``) -> HALF_OPEN
(one probe allowed; success closes, failure re-opens).
"""
from __future__ import annotations

import threading
import time
from enum import Enum


class CircuitOpenError(RuntimeError):
    """Raised when a call is rejected because the circuit is open."""


class State(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3,
                 recovery_timeout: float = 30.0, clock=time.monotonic):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._state = State.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
        self.total_rejected = 0
        self.total_opened = 0

    @property
    def state(self) -> State:
        with self._lock:
            return self._effective_state()

    def _effective_state(self) -> State:
        if (self._state is State.OPEN
                and self._clock() - self._opened_at >= self.recovery_timeout):
            return State.HALF_OPEN
        return self._state

    def allow(self) -> bool:
        """Whether a call may proceed now (claims the half-open probe)."""
        with self._lock:
            state = self._effective_state()
            if state is State.CLOSED:
                return True
            if state is State.OPEN:
                self.total_rejected += 1
                return False
            # HALF_OPEN: exactly one probe at a time.
            if self._probe_in_flight:
                self.total_rejected += 1
                return False
            self._state = State.HALF_OPEN
            self._probe_in_flight = True
            return True

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._probe_in_flight = False
            self._state = State.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self._probe_in_flight = False
            self._consecutive_failures += 1
            if (self._state is State.HALF_OPEN
                    or self._consecutive_failures >= self.failure_threshold):
                self._state = State.OPEN
                self._opened_at = self._clock()
                self.total_opened += 1
