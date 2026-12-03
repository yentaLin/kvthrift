"""SSD write budget (RQ3, 'write-aware').

A token bucket of bytes that refills over a day.  Two effects on the policy:
* hard limit: a block may be written only if the bucket holds enough bytes;
* soft limit: the shadow price lambda (seconds of expected TTFT saving that one byte of
  writes must buy) rises as the bucket empties, lambda = lambda0 / fill.  It enters W_k in
  equation 1, so admission gets stricter before the budget runs out.

lambda0_s_per_gib is the exchange rate with a full bucket: writing 1 GiB must save that many
seconds of expected resume latency.
"""


class WriteBudget:
    def __init__(self, bytes_per_day: float = 20 * 2**30, lambda0_s_per_gib: float = 4.0,
                 clock=None, start_full: bool = True):
        import time
        self.capacity = float(bytes_per_day)
        self.rate = self.capacity / 86400.0
        self.lambda0 = lambda0_s_per_gib / 2**30
        self.clock = clock or time.time
        self.level = self.capacity if start_full else 0.0
        self.last = self.clock()
        self.written = 0          # bytes actually charged
        self.denied = 0           # bytes refused by the hard limit

    def _refill(self):
        now = self.clock()
        self.level = min(self.capacity, self.level + max(0.0, now - self.last) * self.rate)
        self.last = now

    def fill(self) -> float:
        self._refill()
        return self.level / self.capacity if self.capacity > 0 else 0.0

    def can_write(self, nbytes: int) -> bool:
        self._refill()
        return nbytes <= self.level

    def charge(self, nbytes: int):
        self._refill()
        self.level = max(0.0, self.level - nbytes)
        self.written += nbytes

    def shadow_price(self) -> float:
        """lambda in seconds per byte."""
        return self.lambda0 / max(self.fill(), 0.02)
