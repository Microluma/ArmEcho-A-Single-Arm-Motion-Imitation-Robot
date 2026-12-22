"""Single-slot 'latest frame' mailbox shared by the online Phase 9 scripts.

A producer overwrites the slot when the consumer has not picked the previous
item yet (older items are dropped, counted in ``replaced``); the consumer always
works on the freshest item.  This is the queue policy that keeps latency bounded
when capture, MediaPipe and the retargeting solver run at different rates.
"""

from __future__ import annotations

from threading import Condition


class LatestMailbox:
    def __init__(self):
        self._condition = Condition()
        self._value = None
        self._closed = False
        self.captured = 0
        self.replaced = 0

    @property
    def closed(self):
        return self._closed

    def put(self, value):
        with self._condition:
            if self._closed:
                return False
            if self._value is not None:
                self.replaced += 1
            self._value = value
            self.captured += 1
            self._condition.notify()
            return True

    def take(self, timeout=None):
        """Return the newest value, or None on timeout / closed-and-empty."""
        with self._condition:
            if timeout is not None:
                from time import monotonic
                deadline = monotonic() + timeout
                while self._value is None and not self._closed:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return None
                    self._condition.wait(remaining)
            else:
                while self._value is None and not self._closed:
                    self._condition.wait()
            if self._value is None:
                return None
            value, self._value = self._value, None
            return value

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def drained(self):
        """True once the producer closed the mailbox and nothing is left to take."""
        with self._condition:
            return self._closed and self._value is None

    def __len__(self):
        with self._condition:
            return 0 if self._value is None else 1


__all__ = ["LatestMailbox"]
