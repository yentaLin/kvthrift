"""Block value (midterm section 3.3, equations 1, 4, 5, 6).

    V_k(t) = p_k(t) * (c_k - r_k) - W_k                                  (1)

A released block is written to the SSD if V_k > 0 and dropped otherwise.  All terms are in
seconds.  c_k comes from the device profile, c = alpha*n + beta*n*(start + n/2) (equation 6
for a block of n tokens that starts at token `start`), r_k from the read throughput, and
W_k = write time + lambda * bytes, where lambda is the write budget's shadow price.

The same quantities also rank the victims.  Releasing a block from RAM costs, in expectation,

    loss_k = min( p_k * r_k + W_k ,  p_k * c_k )      (store it)  vs  (drop it)

and the minimum picks "store" exactly when V_k > 0.  Blocks are released in increasing order
of loss per byte freed, so a block that already has an SSD copy (W_k = 0) goes first.
"""

from dataclasses import dataclass


def p_block(p_ctx) -> float:
    """Equation 4: the block is needed if any conversation that contains it returns."""
    q = 1.0
    for p in p_ctx:
        q *= 1.0 - p
    return 1.0 - q


def block_value(p: float, c: float, r: float, W: float) -> float:
    """Equation 1."""
    return p * (c - r) - W


@dataclass
class Candidate:
    col: object
    p: float
    c: float
    r: float
    W: float
    V: float
    action: str          # "store" | "drop" | "compress"
    loss: float
    resident: int
    unbacked: int        # bytes that a store would have to write
    lru: float           # last use of the most recently used conversation that contains it

    @property
    def density(self) -> float:
        return self.loss / max(1, self.resident)
