"""Tách bài hát thành: lead vocal (khô), back vocal, vocal FX (echo+reverb), trống, bass, nhạc.

Dùng: .venv/bin/python split.py <file audio> [--preset fast|balanced|quality] [--stems drums bass ...]
Tải trước toàn bộ model: .venv/bin/python split.py --download
Giao diện đồ họa: .venv/bin/python app.py
"""
import argparse
import re
import shutil
import subprocess
import time
import wave
from pathlib import Path

import torch
from audio_separator.separator import Separator

import parallel
import progress

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
TIMINGS_FILE = OUTPUT_DIR / "timings.json"  # lịch sử tốc độ, để ước lượng thời gian còn lại

# overlap càng cao -> càng nhiều cửa sổ chồng lấn -> kỹ hơn nhưng chậm hơn
PRESETS = {
    "fast": {"overlap": 2, "shifts": 1, "demucs_overlap": 0.25, "demucs": "htdemucs.yaml"},
    "balanced": {"overlap": 4, "shifts": 2, "demucs_overlap": 0.25, "demucs": "htdemucs_ft.yaml"},
    "quality": {"overlap": 8, "shifts": 4, "demucs_overlap": 0.5, "demucs": "htdemucs_ft.yaml"},
}

VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt"
ALL_MODELS = [VOCAL_MODEL, KARAOKE_MODEL, DEREVERB_MODEL, *sorted({p["demucs"] for p in PRESETS.values()})]

# Không có GPU CUDA thì chạy CPU: tắt autocast (CPU sẽ chạy bfloat16, thường chậm hơn float32 trên CPU phổ thông)
HAS_GPU = torch.cuda.is_available()
DEVICE = torch.cuda.get_device_name(0) if HAS_GPU else "CPU"

# stem -> tên file đầu ra
STEMS = {
    "lead": "vocal_lead_dry",
    "lead_wet": "vocal_lead",
    "back": "vocal_back",
    "fx": "vocal_fx_echo_reverb",
    "drums": "drums",
    "bass": "bass",
    "other": "music_other",
    "vocal_full": "vocal_full",
    "instrumental_full": "instrumental_full",
}
DEFAULT_STEMS = tuple(s for s in STEMS if s != "lead_wet")


def run(sep, model, src, work):
    """Chạy 1 model, trả về {tên stem viết thường: đường dẫn file}."""
    t = time.time()
    sep.load_model(model_filename=model)
    stems = {}
    for f in sep.separate(str(src)):
        p = Path(f) if Path(f).is_absolute() else work / f
        stem = re.findall(r"_\(([^)]+)\)_", p.name)[-1].lower()
        stems[stem] = p
    print(f"[{time.time() - t:6.1f}s] {model} -> {sorted(stems)}", flush=True)
    return stems


def separate(audio, preset="balanced", stems=DEFAULT_STEMS, out=None, on_progress=None, on_eta=None, threads=None):
    """Chạy chuỗi tách, trả về (thư mục output, {stem: đường dẫn file}).

    Chỉ chạy những bước cần cho các stem được yêu cầu (khóa của STEMS).
    on_progress(i, n, mô tả) được gọi trước mỗi bước.
    on_eta(số giây còn lại hoặc None) được gọi khoảng mỗi giây trong lúc chạy.
    threads là số luồng CPU được dùng (mặc định: tất cả); không có tác dụng khi chạy GPU.
    """
    audio = Path(audio)
    cfg = PRESETS[preset]
    stems = set(stems)
    if not stems or stems - set(STEMS):
        raise ValueError(f"stems phải nằm trong {list(STEMS)}")
    if out is None:
        out = OUTPUT_DIR / f"{audio.stem}_{preset}"
        if out.exists():
            shutil.rmtree(out)
    work = Path(out) / "_work"
    work.mkdir(parents=True)

    need_fx = bool(stems & {"lead", "fx"})
    need_back = need_fx or bool(stems & {"lead_wet", "back"})
    need_instruments = bool(stems & {"drums", "bass", "other"})

    sep = Separator(
        log_level=30,
        model_file_dir=str(MODEL_DIR),
        output_dir=str(work),
        output_format="FLAC",
        use_autocast=HAS_GPU,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": 1,
            "overlap": cfg["overlap"],
            "pitch_shift": 0,
        },
        demucs_params={
            "segment_size": "Default",
            "shifts": cfg["shifts"],
            "overlap": cfg["demucs_overlap"],
            "segments_enabled": True,
        },
    )

    models = [VOCAL_MODEL]
    models += [KARAOKE_MODEL] * need_back + [DEREVERB_MODEL] * need_fx + [cfg["demucs"]] * need_instruments
    n = len(models)
    i = 0

    def tick(desc):
        nonlocal i
        if on_progress:
            on_progress(i, n, desc)
        tracker.start(i)
        i += 1

    # giải mã bằng ffmpeg trước: đọc được mọi định dạng, kể cả file sai đuôi (vd. m4a đặt tên .mp3)
    wav = work / "input.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(audio), "-vn", "-ar", "44100", "-ac", "2", str(wav)], check=True
    )

    with wave.open(str(wav)) as w:
        duration = w.getnframes() / w.getframerate()
    workers, device_kind = 1, "cuda"
    if not HAS_GPU:
        workers, per_worker = parallel.plan(threads)
        parallel.configure(workers, per_worker)
        device_kind = f"cpu{workers}x{per_worker}"  # tốc độ khác nhau theo cách chia luồng nên lưu lịch sử riêng
        print(f"CPU: {workers} đoạn cùng lúc x {per_worker} luồng", flush=True)
    steps = [progress.Step(m, cfg, MODEL_DIR, device_kind) for m in models]
    with progress.Tracker(steps, duration, on_eta or (lambda s: None), TIMINGS_FILE, group=workers) as tracker:
        produced = _run_steps(sep, cfg, wav, work, need_back, need_fx, need_instruments, tick)

    result = {}
    for stem in STEMS:
        if stem in stems:
            result[stem] = Path(out) / f"{STEMS[stem]}.flac"
            shutil.copy(produced[stem], result[stem])
    shutil.rmtree(work)
    return Path(out), result


def _run_steps(sep, cfg, wav, work, need_back, need_fx, need_instruments, tick):
    tick("Tách vocal / instrumental")
    s1 = run(sep, VOCAL_MODEL, wav, work)
    produced = {"vocal_full": s1["vocals"], "instrumental_full": s1["instrumental"]}
    if need_back:
        tick("Tách lead / back vocal")
        s2 = run(sep, KARAOKE_MODEL, s1["vocals"], work)
        produced["lead_wet"] = s2["vocals"]
        produced["back"] = s2["instrumental"]
    if need_fx:
        tick("Tách echo / reverb")
        s3 = run(sep, DEREVERB_MODEL, produced["lead_wet"], work)
        produced["lead"] = s3["dry"]
        produced["fx"] = s3["no dry"]
    if need_instruments:
        tick("Tách trống / bass / nhạc")
        s4 = run(sep, cfg["demucs"], s1["instrumental"], work)
        produced["drums"] = s4["drums"]
        produced["bass"] = s4["bass"]
        produced["other"] = s4["other"]
    return produced


def download_models():
    """Tải mọi model còn thiếu vào models/ (bỏ qua file đã có)."""
    sep = Separator(log_level=30, model_file_dir=str(MODEL_DIR), info_only=True)
    for i, model in enumerate(ALL_MODELS, 1):
        t = time.time()
        print(f"[{i}/{len(ALL_MODELS)}] {model}", flush=True)
        sep.download_model_and_data(model)
        print(f"    xong sau {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path, nargs="?")
    ap.add_argument("--download", action="store_true", help="chỉ tải toàn bộ model rồi thoát")
    ap.add_argument("--preset", choices=PRESETS, default="balanced")
    ap.add_argument("--stems", nargs="+", choices=STEMS, default=DEFAULT_STEMS, help="các stem cần xuất")
    ap.add_argument("--out", type=Path, help="thư mục đầu ra (mặc định: output/<tên bài>_<preset>)")
    ap.add_argument("--threads", type=int, help="số luồng CPU được dùng (mặc định: tất cả; bỏ qua khi có GPU)")
    args = ap.parse_args()
    if args.download:
        download_models()
        return
    if args.audio is None:
        ap.error("thiếu file audio")
    print(f"Thiết bị: {DEVICE}", flush=True)

    def on_progress(i, n, desc):
        print(f"STEP {i + 1}/{n}: {desc}", flush=True)

    def on_eta(seconds):
        print(f"ETA {'?' if seconds is None else round(seconds)}", flush=True)

    t0 = time.time()
    out, _ = separate(args.audio, args.preset, args.stems, args.out, on_progress, on_eta, args.threads)
    print(f"Xong sau {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
