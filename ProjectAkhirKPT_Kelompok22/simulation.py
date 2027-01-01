"""Logika inti simulasi Monte Carlo untuk estimasi Pi.

Catatan penting (Windows/macOS): fungsi worker harus berada di level modul
agar bisa di-pickle oleh multiprocessing (metode 'spawn').
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np

CHUNK_SIZE = 250_000  # jumlah titik per tugas (menjaga memori kecil & beban merata)
MAX_SIMULATIONS = 100_000_000
WINDOWS_MAX_WORKERS = 61  # batas keras ProcessPoolExecutor di Windows

ProgressFn = Optional[Callable[[float], None]]


@dataclass
class RunResult:
    label: str
    workers: int
    n: int
    inside: int
    seconds: float
    pids: set = field(default_factory=set)  # PID proses yang benar-benar mengerjakan tugas

    @property
    def pi(self) -> float:
        return 4.0 * self.inside / self.n

    @property
    def error(self) -> float:
        return abs(self.pi - math.pi)

    @property
    def processes_used(self) -> int:
        return len(self.pids)


def available_workers() -> int:
    """Jumlah core logis yang aman dipakai (Windows dibatasi 61)."""
    cpu = os.cpu_count() or 1
    return min(cpu, WINDOWS_MAX_WORKERS) if sys.platform == "win32" else cpu


@contextmanager
def _isolated_main():
    """Cegah worker (mode 'spawn' di Windows/macOS) meng-import ulang skrip utama.

    Saat dijalankan lewat `streamlit run`, __main__ adalah launcher Streamlit yang
    tidak bisa di-import ulang oleh worker -> BrokenProcessPool. Worker hanya
    butuh modul `simulation`, jadi info __main__ disembunyikan sementara.
    """
    main = sys.modules.get("__main__")
    saved = {k: getattr(main, k) for k in ("__file__", "__spec__") if hasattr(main, k)}
    try:
        for k in saved:
            if k == "__file__":
                delattr(main, k)
            else:
                setattr(main, k, None)
        yield
    finally:
        for k, v in saved.items():
            setattr(main, k, v)


def _make_pool(workers: int) -> ProcessPoolExecutor:
    workers = max(1, min(workers, WINDOWS_MAX_WORKERS if sys.platform == "win32" else workers))
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def make_tasks(n: int, seed: int) -> list[tuple[int, np.random.SeedSequence]]:
    """Bagi n titik menjadi potongan tetap. Seed tiap potongan independen,
    sehingga hasil Serial dan Parallel IDENTIK untuk seed yang sama."""
    full, rest = divmod(n, CHUNK_SIZE)
    sizes = [CHUNK_SIZE] * full + ([rest] if rest else [])
    seeds = np.random.SeedSequence(seed).spawn(len(sizes))
    return list(zip(sizes, seeds))


def count_inside(task: tuple[int, np.random.SeedSequence]) -> tuple[int, int]:
    """Worker: hitung titik acak di dalam seperempat lingkaran radius 1.

    Mengembalikan (jumlah_di_dalam, PID proses) — PID dipakai sebagai bukti
    bahwa pekerjaan memang dibagi ke beberapa proses.
    """
    size, seed = task
    rng = np.random.default_rng(seed)
    x = rng.random(size)
    y = rng.random(size)
    return int(np.count_nonzero(x * x + y * y <= 1.0)), os.getpid()


def _consume(results: Iterable[tuple[int, int]], total: int, progress: ProgressFn):
    """Jumlahkan hasil. Waktu yang dipakai callback progres dicatat agar bisa
    dikeluarkan dari pengukuran (UI tidak boleh memengaruhi hasil benchmark)."""
    inside, done, cb_time = 0, 0, 0.0
    pids: set[int] = set()
    step = max(1, total // 50)
    for count, pid in results:
        inside += count
        pids.add(pid)
        done += 1
        if progress and (done % step == 0 or done == total):
            t = time.perf_counter()
            progress(done / total)
            cb_time += time.perf_counter() - t
    return inside, pids, cb_time


def run_serial(n: int, seed: int, progress: ProgressFn = None) -> RunResult:
    tasks = make_tasks(n, seed)
    t0 = time.perf_counter()
    inside, pids, cb = _consume((count_inside(t) for t in tasks), len(tasks), progress)
    elapsed = time.perf_counter() - t0 - cb
    return RunResult("Serial", 1, n, inside, elapsed, pids)


def run_parallel(n: int, workers: int, seed: int, include_startup: bool = True,
                 progress: ProgressFn = None) -> RunResult:
    tasks = make_tasks(n, seed)
    workers = max(1, min(workers, len(tasks), available_workers() if sys.platform == "win32" else workers))
    chunksize = max(1, len(tasks) // (workers * 8))
    with _isolated_main():
        if include_startup:
            t0 = time.perf_counter()
            with _make_pool(workers) as ex:
                inside, pids, cb = _consume(ex.map(count_inside, tasks, chunksize=chunksize),
                                            len(tasks), progress)
            elapsed = time.perf_counter() - t0 - cb
        else:
            with _make_pool(workers) as ex:
                # pemanasan: paksa semua proses dibuat & modul di-import dulu
                list(ex.map(count_inside, [(1, np.random.SeedSequence(0))] * workers * 2))
                t0 = time.perf_counter()
                inside, pids, cb = _consume(ex.map(count_inside, tasks, chunksize=chunksize),
                                            len(tasks), progress)
                elapsed = time.perf_counter() - t0 - cb
    return RunResult("Parallel", workers, n, inside, elapsed, pids)


def measure_rate(points: int = 500_000) -> float:
    """Kalibrasi singkat: titik/detik untuk 1 proses (dipakai untuk estimasi waktu)."""
    tasks = make_tasks(points, 0)
    count_inside(tasks[0])  # pemanasan
    t0 = time.perf_counter()
    for t in tasks:
        count_inside(t)
    return points / max(time.perf_counter() - t0, 1e-9)


def sample_points(m: int, seed: int):
    """Titik sampel untuk visualisasi (terpisah dari simulasi utama)."""
    rng = np.random.default_rng(seed + 12345)
    x, y = rng.random(m), rng.random(m)
    return x, y, (x * x + y * y) <= 1.0


def worker_ladder(max_workers: int) -> list[int]:
    """1, 2, 4, 8, … lalu ditutup dengan jumlah worker maksimum."""
    ladder, w = [], 1
    while w < max_workers:
        ladder.append(w)
        w *= 2
    ladder.append(max_workers)
    return sorted(set(ladder))
