"""Ước lượng thời gian còn lại của một lần tách.

audio-separator báo tiến độ qua các vòng tqdm: mỗi model Roformer chạy 1 vòng, Demucs chạy 1 vòng cho mỗi
model con nhân với số shift. Module này thay các vòng tqdm đó để biết bước hiện tại đã chạy được bao nhiêu phần,
rồi cộng thêm thời gian dự đoán cho các bước chưa chạy.

Thời gian thực của mỗi bước (giây trên mỗi giây nhạc) được lưu vào output/timings.json, nên từ lần chạy thứ hai
trở đi ước lượng sẽ sát với đúng máy này. Khi chưa có lịch sử, app dùng tỉ lệ chi phí mặc định giữa các model,
lấy theo tốc độ đo được của bước đang chạy.
"""
import json
import os
import time
import types

import yaml
from audio_separator.separator.architectures import mdxc_separator
from audio_separator.separator.uvr_lib_v5.demucs import apply as demucs_apply

# Chi phí tương đối của một lượt model (overlap = 1, hoặc 1 model Demucs × 1 shift) trên mỗi giây nhạc.
# Chỉ dùng khi chưa có lịch sử cho bước đó. Đo trên CPU, mức Nhanh: 317s / 130s / 112s / 30s cho 15s nhạc.
BASE_COST = {
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": 1.0,
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": 0.41,
    "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt": 0.35,
    "demucs": 0.14,
}

_active = None  # Tracker đang nhận tiến độ từ các vòng tqdm


class _Bar:
    """Thay cho tqdm: báo tiến độ cho Tracker đang chạy, không vẽ thanh tiến độ."""

    def __init__(self, iterable, *args, **kwargs):
        self.items = list(iterable)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        tracker = _active
        if tracker:
            tracker.bar_start(len(self.items))
        for n, item in enumerate(self.items, 1):
            yield item
            # tới đây thì thân vòng lặp của phần tử thứ n đã chạy xong
            if tracker:
                tracker.bar_update(n)
        if tracker:
            tracker.bar_end()


mdxc_separator.tqdm = _Bar
demucs_apply.tqdm = types.SimpleNamespace(tqdm=_Bar)


class Step:
    def __init__(self, model, cfg, model_dir, device_kind):
        if model.endswith(".yaml"):
            n_models = len(yaml.safe_load((model_dir / model).read_text())["models"])
            self.bars = n_models * max(1, cfg["shifts"])
            self.cost = BASE_COST["demucs"] * self.bars / (1 - cfg["demucs_overlap"])
            param = f"shifts={cfg['shifts']},overlap={cfg['demucs_overlap']}"
        else:
            self.bars = 1
            self.cost = BASE_COST.get(model, 1.0) * cfg["overlap"]
            param = f"overlap={cfg['overlap']}"
        self.key = f"{device_kind}|{model}|{param}"


class Tracker:
    def __init__(self, steps, duration, on_eta, history_file, interval=1.0, group=1):
        self.steps = steps
        self.duration = max(duration, 1.0)
        self.on_eta = on_eta
        self.history_file = history_file
        self.interval = interval
        self.group = group  # số đoạn chạy cùng lúc
        self.history = self._load()
        self.rate = None  # giây trên (đơn vị chi phí × giây nhạc), đo từ các bước đã xong trong lần này
        self.i = -1
        self.last_report = 0.0

    def __enter__(self):
        global _active
        _active = self
        return self

    def __exit__(self, exc_type, *_):
        global _active
        _active = None
        if exc_type is None:
            self._finish_step()

    # --- lịch sử ---

    def _load(self):
        try:
            return json.loads(self.history_file.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self):
        # đọc lại trước khi ghi để không đè số liệu của job khác chạy song song
        history = self._load()
        history.update(self.history)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.history_file.with_name(f"{self.history_file.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(history, indent=1, sort_keys=True))
        tmp.replace(self.history_file)

    # --- các bước ---

    def start(self, i):
        self._finish_step()
        self.i = i
        self.t0 = time.time()
        self.infer_t0 = None
        self.bars_done = 0
        self.bar_total = 0
        self.bar_n = 0
        self.report(force=True)

    def _finish_step(self):
        if self.i < 0:
            return
        step = self.steps[self.i]
        took = time.time() - self.t0
        self.rate = took / (step.cost * self.duration)
        per_sec = took / self.duration
        old = self.history.get(step.key)
        self.history[step.key] = per_sec if old is None else 0.5 * old + 0.5 * per_sec
        self._save()
        self.i = -1

    def bar_start(self, total):
        if self.infer_t0 is None:
            self.infer_t0 = time.time()
        self.bar_total, self.bar_n = total, 0

    def bar_update(self, n):
        # các đoạn chạy cùng lúc xong gần như cùng lúc: đợi đủ nhóm, nếu không ước lượng đầu tiên sẽ dài gấp `group` lần
        if n % self.group and n != self.bar_total:
            return
        self.bar_n = n
        self.report()

    def bar_end(self):
        self.bars_done += 1
        self.bar_total = self.bar_n = 0

    # --- ước lượng ---

    def _predict(self, step):
        if step.key in self.history:
            return self.history[step.key] * self.duration
        if self.rate is not None:
            return self.rate * step.cost * self.duration
        return None

    def remaining(self):
        """Số giây còn lại, hoặc None nếu chưa đủ dữ liệu để đoán."""
        if self.i < 0:
            return None
        step = self.steps[self.i]
        now = time.time()
        elapsed = now - self.t0
        frac = (self.bars_done + (self.bar_n / self.bar_total if self.bar_total else 0)) / step.bars
        frac = min(frac, 1.0)
        predicted = self._predict(step)

        live = None
        if frac > 0 and self.infer_t0 is not None:
            live = (self.infer_t0 - self.t0) + (now - self.infer_t0) / frac
        if live is not None and predicted is not None:
            w = min(1.0, frac / 0.3)  # tin dần vào tốc độ đo được khi bước chạy được tới 30%
            total = (1 - w) * predicted + w * live
        else:
            total = live if live is not None else predicted
        if total is None:
            return None

        rate = self.rate
        if rate is None and live is not None:
            rate = live / (step.cost * self.duration)
        left = max(0.0, total - elapsed)
        for nxt in self.steps[self.i + 1 :]:
            if nxt.key in self.history:
                left += self.history[nxt.key] * self.duration
            elif rate is not None:
                left += rate * nxt.cost * self.duration
            else:
                return None
        return left

    def report(self, force=False):
        now = time.time()
        if force or now - self.last_report >= self.interval:
            self.last_report = now
            self.on_eta(self.remaining())
