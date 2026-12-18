"""One private, bounded mailbox per native worker.

The limit counts protocol events and does not bound the final answer or a
single event's size. Backpressure reaches the worker via the pipe. A shutdown
drains bytes without delivering obsolete events until the child terminates.
"""

from __future__ import annotations

import queue
import threading
import time


class Mailbox:
    def __init__(self, capacity: int):
        if type(capacity) is not int or not 1 <= capacity <= 4096:
            raise ValueError("stream_queue must be an integer between 1 and 4096")
        self.capacity = capacity
        self.queue = queue.Queue(maxsize=capacity)
        self._stop = threading.Event()
        self._peak = 0
        self._stalls = 0
        self._wait_ns = 0

    def _publish(self, raw):
        if self._stop.is_set():
            return
        try:
            self.queue.put_nowait(raw)
        except queue.Full:
            self._stalls += 1
            start = time.perf_counter_ns()
            try:
                while not self._stop.is_set():
                    try:
                        self.queue.put(raw, timeout=0.025)
                        break
                    except queue.Full:
                        continue
            finally:
                self._wait_ns += time.perf_counter_ns() - start
        # Observed queue occupancy, not a byte or heap watermark.
        self._peak = max(self._peak, self.queue.qsize())

    def drain(self, stream):
        try:
            for raw in stream:
                self._publish(raw)
        finally:
            self._publish(None)

    def retire(self):
        self._stop.set()

    def snapshot(self):
        return {
            "capacity": self.capacity,
            "observed_peak": self._peak,
            "full_encounters": self._stalls,
            "blocked_ns": self._wait_ns,
        }
