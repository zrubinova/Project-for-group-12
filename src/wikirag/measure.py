"""Wall time and peak memory of a block of code, for the scaling measurements."""

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

import psutil


@dataclass
class Measurement:
    seconds: float = 0.0
    peak_rss_mb: float = 0.0


@contextmanager
def measure(interval_s: float = 0.05):
    """Usage:
        with measure() as m:
            do_work()
        print(m.seconds, m.peak_rss_mb)

    Peak RSS is sampled by a background thread, so it is the peak of the whole
    process during the block (including memory allocated before it).
    """
    proc = psutil.Process()
    m = Measurement()
    peak = proc.memory_info().rss
    stop = threading.Event()

    def sample():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, proc.memory_info().rss)
            stop.wait(interval_s)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    start = time.perf_counter()
    try:
        yield m
    finally:
        m.seconds = time.perf_counter() - start
        stop.set()
        t.join()
        peak = max(peak, proc.memory_info().rss)
        m.peak_rss_mb = peak / 2**20
