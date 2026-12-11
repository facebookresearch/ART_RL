# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import gc
import threading
import time
import unittest
from unittest import mock

from harness import controller_profile as cp


class ControllerProfileTest(unittest.TestCase):
    def tearDown(self) -> None:
        if cp._gc_callback in gc.callbacks:
            gc.callbacks.remove(cp._gc_callback)
        cp._started = False
        cp._stats.reset()

    def test_disabled_is_noop(self) -> None:
        with mock.patch.object(cp, "ENABLED", False):
            cp.add("x", 1.0)
            with cp.phase("y"):
                pass
            self.assertEqual(dict(cp._stats.phase_count), {})

            async def run() -> None:
                self.assertIsNone(cp.start())

            asyncio.run(run())
            self.assertNotIn(cp._gc_callback, gc.callbacks)

    def test_phases_lag_and_gc_are_summarized(self) -> None:
        with mock.patch.object(cp, "ENABLED", True), mock.patch.dict(
            "os.environ",
            {"TT_CONTROLLER_PROFILE_INTERVAL": "0.01", "TT_CONTROLLER_PROFILE_SEC": "999"},
        ):

            async def run() -> None:
                task = cp.start()
                self.assertIsNotNone(task)
                self.assertIsNone(cp.start())  # once per process
                await asyncio.sleep(0)  # let the sampler enter its sleep
                with cp.phase("plan"):
                    time.sleep(0.05)  # blocks the loop: shows up as lag
                cp.add("plan", 0.01)
                gc.collect()
                await asyncio.sleep(0.05)
                task.cancel()

            asyncio.run(run())
            self.assertEqual(cp._stats.phase_count["plan"], 2)
            self.assertGreaterEqual(cp._stats.phase_max["plan"], 0.05)
            self.assertGreaterEqual(max(cp._stats.lags), 0.03)
            self.assertGreaterEqual(cp._stats.gc_count[2], 1)
            line = cp.summarize(10.0, cpu_proc=5.0, cpu_loop=4.0)
            self.assertIn("[controller-profile]", line)
            self.assertIn("cpu_proc=0.50", line)
            self.assertIn("cpu_loop=0.40", line)
            self.assertIn("plan=2x", line)
            self.assertIn("g2=", line)
            # summarize resets the window
            self.assertEqual(dict(cp._stats.phase_count), {})
            self.assertEqual(cp._stats.lags, [])


if __name__ == "__main__":
    unittest.main()


class StackSamplerTest(unittest.TestCase):
    def test_busy_function_is_attributed(self) -> None:
        def burn() -> None:
            t = time.perf_counter()
            while time.perf_counter() - t < 0.03:
                sum(range(100))

        async def run() -> str:
            sampler = cp._StackSampler(threading.get_ident(), interval=0.002)
            for _ in range(10):
                burn()
                await asyncio.sleep(0.01)
            return sampler.report()

        line = asyncio.run(run())
        self.assertTrue(line.startswith("[controller-profile-stacks] busy="))
        self.assertIn("burn", line)
