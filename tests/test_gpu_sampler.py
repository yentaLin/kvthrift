"""Self-tests for harness.gpu_sampler parsing (no ioreg call, no MLX, < 1 s).

    uv run python -m tests.test_gpu_sampler
"""

from harness import gpu_sampler as gs

TEXT = '''+-o AGXDeviceUserClient  <class AGXDeviceUserClient>
    {
      "IOUserClientCreator" = "pid 414, WindowServer"
      "AppUsage" = ({"API"="Metal","lastSubmittedTime"=1,"accumulatedGPUTime"=1000},{"API"="Metal","lastSubmittedTime"=2,"accumulatedGPUTime"=500})
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient>
    {
      "IOUserClientCreator" = "pid 780, mediaanalysisd"
      "AppUsage" = ()
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient>
    {
      "IOUserClientCreator" = "pid 414, WindowServer"
      "AppUsage" = ({"API"="Metal","lastSubmittedTime"=3,"accumulatedGPUTime"=250})
    }
'''


def test_parse_and_deltas():
    c = gs.parse_clients(TEXT)
    assert c == {(414, "WindowServer"): 1750, (780, "mediaanalysisd"): 0}, c
    later = {(414, "WindowServer"): 1750 + 2_000_000, (780, "mediaanalysisd"): 5_000_000,
             (999, "new"): 7}
    rows = gs.deltas(c, later, wall_ns=10_000_000)
    assert [r["name"] for r in rows] == ["mediaanalysisd", "WindowServer"], rows  # new client: no baseline
    assert rows[0]["gpu_share"] == 0.5 and rows[1]["gpu_ms"] == 2.0
    assert gs.deltas(later, c, 1) == []                    # counters going backwards ignored
    assert gs.parse_util('"Device Utilization %"=42') == 42 and gs.parse_util("") is None


if __name__ == "__main__":
    test_parse_and_deltas()
    print("tests/test_gpu_sampler.py: all passed")
