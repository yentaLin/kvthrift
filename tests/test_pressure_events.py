"""Self-tests for the F3 event matching (bench/pressure_events). No MLX, < 1 s.

    uv run python -m tests.test_pressure_events
"""

from benchmarks.measurement.pressure_events import match_events, transitions

S = 10**9


def test_transitions():
    poll = [(0, 1), (1, 1), (2, 2), (3, 2), (4, 1)]
    assert transitions(poll) == [(2, 2), (4, 1)]
    assert transitions([(0, 1)]) == []


def test_match():
    trans = [(10 * S, 2), (20 * S, 4), (30 * S, 1), (40 * S, 2)]
    events = [(int(10.2 * S), 2), (int(19.8 * S), 4), (int(31 * S), 1), (int(33 * S), 2)]
    m = match_events(trans, events, window_s=5)
    lat = [round(x["latency_ms"]) for x in m["matched"]]
    assert lat == [200, -200, 1000], lat                 # event before a coarse poll is fine
    assert m["missed"] == [{"t_ns": 40 * S, "level": 2}]  # 33 s event is outside 40 s - 0.5 s
    assert m["unsolicited"] == [{"t_ns": 33 * S, "level": 2}]
    # an event is used once
    m = match_events([(1 * S, 2), (2 * S, 2)], [(int(1.1 * S), 2)], window_s=5)
    assert len(m["matched"]) == 1 and len(m["missed"]) == 1


if __name__ == "__main__":
    test_transitions()
    test_match()
    print("tests/test_pressure_events.py: all passed")
