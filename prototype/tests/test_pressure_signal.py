"""Checks for how PressureMonitor reads the VM counters.   python -m tests.test_pressure_signal"""

import unittest
from unittest import mock

from mzmac import osmem
from mzmac.thrift import pressure
from mzmac.thrift.pressure import PressureMonitor, available_pages


class AvailablePagesTest(unittest.TestCase):
    def test_speculative_not_counted_twice(self):
        # XNU: free_count already includes the speculative pages.
        vm = {"free_count": 1000, "inactive_count": 500, "speculative_count": 300}
        self.assertEqual(available_pages(vm), 1500)

    def test_monitor_uses_free_plus_inactive(self):
        total_pages = 10000
        vm = {"free_count": 1000, "inactive_count": 500, "speculative_count": 300,
              "swapouts": 0, "compressions": 0, "decompressions": 0}
        with mock.patch.object(osmem, "total_memory", return_value=total_pages * osmem.PAGE), \
             mock.patch.object(osmem, "vm_stats", return_value=vm), \
             mock.patch.object(osmem, "pressure_level", return_value=1), \
             mock.patch.object(osmem, "swap_used", return_value=0), \
             mock.patch.object(osmem, "footprint", return_value=0):
            sig = PressureMonitor(clock=lambda: 0.0).sample()
        self.assertAlmostEqual(sig.avail_frac, 0.15)

    def test_real_counters_are_consistent(self):
        vm = osmem.vm_stats()
        self.assertLessEqual(vm["speculative_count"], vm["free_count"])
        self.assertEqual(pressure.available_pages(vm), vm["free_count"] + vm["inactive_count"])


if __name__ == "__main__":
    unittest.main()
