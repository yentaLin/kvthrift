"""Policy unit tests: no model, no GPU.   python -m tests.test_policy"""

from mzmac.engine import SimClock
from mzmac.profile import DeviceProfile, fit_alpha_beta
from mzmac.thrift.pressure import BudgetController, PressureSignal, pressure_score
from mzmac.thrift.survival import SurvivalModel
from mzmac.thrift.value import block_value, p_block
from mzmac.thrift.write_budget import WriteBudget
from mzmac import kernels
import numpy as np


def test_survival():
    m = SurvivalModel(horizon_s=600, min_samples=10)
    for g in [5, 10, 20, 30, 60, 60, 90, 120, 300, 900, 3600, 7200]:
        m.add_gap(g)
    assert m.S(0) == 1.0 and m.S(1e9) == 0.0
    xs = [0, 5, 30, 120, 1000, 5000]
    assert all(m.S(a) >= m.S(b) for a, b in zip(xs, xs[1:])), "S never increases"
    for _ in range(4):
        m.add_ended()
    p = [m.p_return(a) for a in (1, 60, 600, 3000)]
    assert all(0 <= x <= 1 for x in p)
    assert p[0] > p[2] > 0, f"return probability should fall with idle time here: {p}"
    assert m.q_ended(3000) > m.q_ended(1), "the longer the silence, the likelier it has ended"
    assert m.p_return(1e9) == 0.0
    print("survival ok:", [round(x, 3) for x in p])


def test_value():
    assert abs(p_block([0.5, 0.5]) - 0.75) < 1e-12, "shared prefix is worth more (eq. 4)"
    prof = DeviceProfile(alpha=4e-3, beta=2e-6)
    c_front, c_rear = prof.recompute_s(0, 256), prof.recompute_s(3840, 256)
    assert c_rear > c_front, "recompute cost grows with position (eq. 6)"
    r, W = 0.02, 0.1
    assert block_value(0.9, c_rear, r, W) > 0 > block_value(0.01, c_rear, r, W)
    a, b = fit_alpha_beta([(s, 256, prof.recompute_s(s, 256)) for s in (0, 512, 1024, 2048)])
    assert abs(a - prof.alpha) < 1e-9 and abs(b - prof.beta) < 1e-12
    print(f"value ok: c_front={c_front:.2f}s c_rear={c_rear:.2f}s")


def test_controller():
    GiB = 2**30
    c = BudgetController(max_budget=4 * GiB, persist=2, recover_persist=3, grow_step=GiB // 2)
    sig = lambda s: PressureSignal(score=s)
    assert c.step(sig(0.9), 3 * GiB) == 4 * GiB, "one high sample is not enough (persist=2)"
    b1 = c.step(sig(0.9), 3 * GiB)
    assert b1 == int(3 * GiB * 0.75), "cut is taken from what is resident"
    assert c.step(sig(0.45), b1) == b1, "hysteresis band: hold"
    for _ in range(2):
        assert c.step(sig(0.1), b1) == b1
    assert c.step(sig(0.1), b1) == b1 + GiB // 2, "slow additive recovery"
    c.step(sig(1.0), b1)
    assert c.step(sig(1.0), b1) <= int(b1 * 0.5) + 1, "critical cuts harder"
    assert pressure_score(1, 0, 0, 0.5) == 0 and pressure_score(2, 0, 0, 0.5) >= 0.6
    assert pressure_score(1, 16 * 2**20, 0, 0.5) == 1.0, "sustained swap-out alone is pressure"
    print("controller ok")


def test_write_budget():
    clock = SimClock()
    wb = WriteBudget(bytes_per_day=2**30, lambda0_s_per_gib=4.0, clock=clock)
    lam_full = wb.shadow_price()
    assert wb.can_write(2**29)
    wb.charge(2**29 + 2**28)
    assert not wb.can_write(2**29), "hard limit"
    assert wb.shadow_price() > 3.9 * lam_full, "price rises as the bucket empties"
    clock.advance(86400)
    assert wb.can_write(2**29), "refills over a day"
    print("write budget ok")


def test_q8():
    x = np.random.default_rng(0).normal(0, 0.3, (8, 256, 64)).astype(np.float16)
    q = kernels.q8_compress(x, x)
    k, _ = kernels.q8_decompress(q)
    span = (x.max(axis=1) - x.min(axis=1)).astype(np.float32).max()
    assert np.abs(k.astype(np.float32) - x.astype(np.float32)).max() <= span / 255 * 0.51 + 1e-3
    q2 = kernels.q8_unpack(kernels.q8_pack(q), 8, 256, 64)
    assert np.array_equal(q2.kq, q.kq) and np.array_equal(q2.vmax, q.vmax)
    assert q.nbytes == kernels.q8_nbytes(8, 256, 64) and q.nbytes < x.nbytes * 2 * 0.52
    print(f"q8 ok: {q.nbytes / (2 * x.nbytes):.3f} of FP16")


def test_price_controller():
    from mzmac.thrift.price import PriceController
    c = PriceController(theta_min=1e-11, growth=4.0, persist=2, recover_persist=2)
    sig = lambda s: PressureSignal(score=s)
    assert c.step(sig(0.0)) == 0.0, "calm system: memory is free, nothing is released"
    c.step(sig(0.8))
    assert c.step(sig(0.8)) == 1e-11
    c.step(sig(0.8))
    assert abs(c.step(sig(0.8)) - 4e-11) < 1e-20, "price keeps rising while pressure persists"
    assert abs(c.step(sig(0.45)) - 4e-11) < 1e-20, "hysteresis band: hold"
    for _ in range(4):
        t = c.step(sig(0.0))
    assert t == 0.0, "price returns to zero after pressure is gone"
    print("price controller ok")


if __name__ == "__main__":
    test_price_controller()
    test_survival(); test_value(); test_controller(); test_write_budget(); test_q8()
    print("ALL POLICY TESTS PASSED")
