"""Chạy suy luận đa luồng trên CPU.

audio-separator đưa từng đoạn nhạc qua model lần lượt, và mỗi lượt không dùng hết được các nhân. Module này chạy
vài đoạn cùng lúc (worker), mỗi worker dùng ít luồng hơn. Các đoạn độc lập với nhau nên kết quả không đổi.
Đo trên i5-12450H (12 luồng): 4 worker × 3 luồng nhanh hơn 1 × 8 mặc định khoảng 1,3 lần.

Có GPU thì không dùng: GPU đã tự chạy song song bên trong từng đoạn.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import psutil
import torch
from audio_separator.separator.architectures import demucs_separator, mdxc_separator

THREADS_PER_WORKER = 3
# mỗi worker cần khoảng 1 GB cho một đoạn 8 giây; tính dư ra, và chừa phần cho model và bộ đệm cả bài
WORKER_RAM = 1.5e9
RESERVED_RAM = 2.5e9

_workers = 1


def plan(threads=None):
    """Chia số luồng CPU thành (số worker, số luồng mỗi worker), giới hạn theo RAM còn trống."""
    threads = max(1, threads or os.cpu_count() or 1)
    by_ram = int((psutil.virtual_memory().available - RESERVED_RAM) / WORKER_RAM)
    workers = max(1, min(threads // THREADS_PER_WORKER, by_ram))
    return workers, threads // workers


def configure(workers, threads_per_worker):
    global _workers
    _workers = workers
    torch.set_num_threads(threads_per_worker)


class _Result:
    """Kết quả chỉ lấy một lần rồi bỏ, để không giữ mọi đoạn của bài trong RAM."""

    def __init__(self, future):
        self.future = future

    def result(self):
        future, self.future = self.future, None
        return future.result()


class _Pool(ThreadPoolExecutor):
    def submit(self, fn, *args, **kwargs):
        return _Result(super().submit(fn, *args, **kwargs))

    def __exit__(self, *exc):
        # có lỗi thì bỏ luôn các đoạn chưa chạy
        self.shutdown(wait=True, cancel_futures=True)


_demix = mdxc_separator.MDXCSeparator.demix
_apply_model = demucs_separator.apply_model


def _parallel_demix(self, mix, override_model_segment_size=None):
    """Giữ nguyên demix gốc (cắt đoạn, cộng chồng lấn), chỉ thay chỗ gọi model bằng kết quả đã chạy sẵn trong pool."""
    if _workers == 1 or not self.is_roformer:
        return _demix(self, mix, override_model_segment_size)
    chunk_starts, run_model = self._roformer_chunk_starts, self._run_roformer_model
    audio = torch.tensor(mix, dtype=torch.float32)
    results = []

    def infer(start, size):
        with torch.no_grad():  # no_grad chỉ có tác dụng trong luồng gọi nó
            return run_model(audio[:, start : start + size])

    with _Pool(_workers) as pool:

        def submit_all(audio_length, chunk_size, step):
            starts = chunk_starts(audio_length, chunk_size, step)
            results.extend(pool.submit(infer, start, chunk_size) for start in starts)
            return starts

        self._roformer_chunk_starts = submit_all
        self._run_roformer_model = lambda part: results.pop(0).result()
        try:
            return _demix(self, mix, override_model_segment_size)
        finally:
            del self._roformer_chunk_starts, self._run_roformer_model


def _parallel_apply_model(**kwargs):
    if _workers == 1:
        return _apply_model(**kwargs)
    with _Pool(_workers) as pool:
        return _apply_model(**kwargs, pool=pool)


mdxc_separator.MDXCSeparator.demix = _parallel_demix
demucs_separator.apply_model = _parallel_apply_model
