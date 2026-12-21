"""Giao diện đồ họa cho split.py. Chạy: .venv/bin/python app.py"""
import html
import json
import time
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import numpy as np
import soundfile as sf

from jobs import JobManager
from split import DEFAULT_STEMS, DEVICE, HAS_GPU, OUTPUT_DIR

UI_DIR = Path(__file__).parent / "ui"

PRESET_CHOICES = [
    ("Nhanh", "fast"),
    ("Cân bằng", "balanced"),
    ("Kỹ (chậm nhất)", "quality"),
]
# stem -> (biểu tượng, nhãn), theo thứ tự hiển thị
STEM_INFO = {
    "lead": ("🎤", "Lead vocal (khô)"),
    "lead_wet": ("🎙️", "Lead vocal (còn echo/reverb)"),
    "back": ("👥", "Back vocal"),
    "fx": ("🌫️", "Echo + reverb"),
    "drums": ("🥁", "Trống"),
    "bass": ("🎸", "Bass"),
    "other": ("🎹", "Nhạc còn lại"),
    "vocal_full": ("🗣️", "Vocal đầy đủ"),
    "instrumental_full": ("🎼", "Instrumental đầy đủ"),
}
STEM_LABELS = {stem: label for stem, (_, label) in STEM_INFO.items()}
CUSTOM = "Tùy chọn"
OUTPUT_SETS = {
    "Đầy đủ": list(DEFAULT_STEMS),
    "Chỉ vocal": ["vocal_full"],
    "Chỉ nhạc nền": ["instrumental_full"],
    "Chỉ trống": ["drums"],
    CUSTOM: None,
}
STATUS_LABELS = {"queued": "Đang chờ", "running": "Đang chạy", "done": "Xong", "error": "Lỗi", "cancelled": "Đã hủy"}
PRESET_LABELS = {value: label.split(" (")[0] for label, value in PRESET_CHOICES}
# bảng màu giao diện: (khóa trong ui/themes.css, tên, 4 màu hiện ở danh sách chọn)
PALETTES = [
    ("default", "Vàng kem", ["#262220", "#f7d23e", "#ecebe6", "#fbfaf6"]),
    ("earth", "Nâu đất", ["#8D7B68", "#A4907C", "#C8B6A6", "#F1DEC9"]),
    ("ocean", "Xanh biển", ["#6096B4", "#93BFCF", "#BDCDD6", "#EEE9DA"]),
    ("violet", "Hồng tím", ["#F8B2B2", "#AF719D", "#8B639B", "#403D88"]),
    ("garden", "Đỏ và xanh lá", ["#BD4444", "#F1DEC4", "#73976A", "#677E61"]),
    ("coral", "Đỏ san hô", ["#EA7B7B", "#D25353", "#9E3B3B", "#FFEAD3"]),
]
PEAKS = 1200  # số cột waveform gửi xuống trình duyệt cho mỗi stem

manager = JobManager()


def elapsed_seconds(job):
    if not job["started"]:
        return None
    return (job["finished"] or time.time()) - job["started"]


def fmt_seconds(seconds):
    seconds = round(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def remaining(job):
    if job["status"] != "running":
        return ""
    left = manager.remaining(job)
    return "Đang ước lượng" if left is None else "~" + fmt_seconds(left)


def jobs_html(selected):
    """Danh sách job dạng bảng tự vẽ: bấm vào đâu trên dòng cũng chọn cả dòng (xem JOBS_JS)."""
    jobs = manager.list()
    if not jobs:
        return "<div class='ms-jobs-empty'>Chưa có job nào. Tải bài hát lên rồi bấm “Tách nhạc”.</div>"
    rows = []
    for i, job in enumerate(jobs):
        spent = elapsed_seconds(job)
        stems = ", ".join(STEM_LABELS[s] for s in job["stems"])
        sel = " is-sel" if job["id"] == selected else ""
        rows.append(
            f"<tr class='ms-job{sel}' data-job='{html.escape(job['id'])}' data-index='{i}'>"
            f"<td class='name'><div>{html.escape(job['name'])}</div><small>{html.escape(job['id'])}</small></td>"
            f"<td>{PRESET_LABELS[job['preset']]}</td>"
            f"<td class='stems' title='{html.escape(stems)}'>{html.escape(stems)}</td>"
            f"<td><span class='ms-chip {job['status']}'>{STATUS_LABELS[job['status']]}</span></td>"
            f"<td class='num'>{fmt_seconds(spent) if spent is not None else ''}</td>"
            f"<td class='num'>{remaining(job)}</td></tr>"
        )
    return (
        "<table class='ms-jobs'><thead><tr><th>Bài</th><th>Mức</th><th>Stem</th><th>Trạng thái</th>"
        f"<th class='num'>Thời gian</th><th class='num'>Còn lại</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


# bấm một dòng: tô sáng ngay rồi báo cho server qua sự kiện select (evt.value = id job)
JOBS_JS = """
element.addEventListener('click', (e) => {
  const row = e.target.closest('tr[data-job]');
  if (!row) return;
  element.querySelectorAll('tr.is-sel').forEach((r) => r.classList.remove('is-sel'));
  row.classList.add('is-sel');
  trigger('select', { index: Number(row.dataset.index), value: row.dataset.job, selected: true });
});
"""


# --- trình phát ---


def stem_peaks(path):
    """Biên độ lớn nhất của từng đoạn, để vẽ waveform. Trả về (peaks, độ dài giây)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    level = np.abs(data).max(axis=1)
    if len(level) == 0:
        return [], 0.0
    n = min(PEAKS, len(level))
    edges = np.linspace(0, len(level), n + 1).astype(int)[:-1]
    peaks = np.maximum.reduceat(level, edges)
    return [round(float(p), 3) for p in peaks], len(level) / sr


def player_data(job):
    """JSON cho trình phát: đường dẫn từng stem kèm waveform (lưu cache peaks.json trong thư mục kết quả)."""
    if not job:
        return json.dumps({"empty": "Bấm vào một job trong danh sách bên dưới để nghe thử từng stem."})
    if job["status"] != "done":
        return json.dumps({"empty": "Kết quả sẽ hiện ở đây khi job tách xong."})
    cache = Path(job["out"]) / "peaks.json"
    try:
        peaks = json.loads(cache.read_text())
    except (OSError, ValueError):
        peaks = {}
    tracks, duration, changed = [], 0.0, False
    for stem in STEM_INFO:
        path = job["files"].get(stem)
        if not path or not Path(path).exists():
            continue
        if stem not in peaks:
            values, seconds = stem_peaks(path)
            peaks[stem] = {"peaks": values, "duration": seconds}
            changed = True
        duration = max(duration, peaks[stem]["duration"])
        icon, label = STEM_INFO[stem]
        tracks.append(
            {
                "stem": stem,
                "icon": icon,
                "label": label,
                "url": "/gradio_api/file=" + quote(str(Path(path).resolve())),
                "peaks": peaks[stem]["peaks"],
            }
        )
    if changed:
        cache.write_text(json.dumps(peaks))
    if not tracks:
        return json.dumps({"empty": "Không tìm thấy file kết quả của job này (có thể đã bị xóa)."})
    return json.dumps({"duration": duration, "tracks": tracks})


# --- trạng thái ---


def status_html(job):
    if not job:
        return (
            "<div class='ms-status'><h1>Tách bài hát thành từng stem</h1>"
            "<div class='box'><div class='info'><div class='name'>Chưa chọn job nào</div>"
            "<div class='msg'>Tải bài hát lên, chọn stem rồi bấm “Tách nhạc”.</div></div></div></div>"
        )
    status = job["status"]
    heading = {
        "queued": "Đang xếp hàng…",
        "running": "Đang tách nhạc…",
        "done": "Stem đã sẵn sàng!",
        "error": "Tách nhạc bị lỗi",
        "cancelled": "Job đã bị hủy",
    }[status]
    spent = elapsed_seconds(job)
    left = manager.remaining(job)
    meta = [PRESET_LABELS[job["preset"]], f"{len(job['stems'])} stem"]
    if spent is not None:
        meta.append(f"đã chạy {fmt_seconds(spent)}")
    bar, eta = "", ""
    if status == "running":
        if left is None:
            bar = "<div class='bar indeterminate'><i></i></div>"
            eta = "<div class='eta'>còn lại<b>…</b></div>"
        else:
            pct = 100 * spent / max(spent + left, 1e-6) if spent else 0
            bar = f"<div class='bar'><i style='width:{pct:.1f}%'></i></div>"
            eta = f"<div class='eta'>còn lại<b>~{fmt_seconds(left)}</b></div>"
    message = job["message"]
    if status == "done":
        message = f"Thư mục: {job['out']}"
    return (
        f"<div class='ms-status'><h1>{heading}</h1><div class='box'><div class='info'>"
        f"<div class='name'>{html.escape(job['name'])}"
        f"<span class='ms-chip {status}'>{STATUS_LABELS[status]}</span></div>"
        f"<div class='msg'>{html.escape(message)} · {' · '.join(meta)}</div>{bar}</div>{eta}</div></div>"
    )


# --- sự kiện ---


def submit(audio, preset, stems):
    if not audio:
        raise gr.Error("Chưa chọn file audio")
    if not stems:
        raise gr.Error("Chưa chọn stem nào")
    return manager.submit(audio, preset, stems)


def pick_job(evt: gr.SelectData):
    return evt.value


def cancel_job(selected):
    if not manager.cancel(selected):
        gr.Info("Job đang xem không còn chạy hay chờ nên không có gì để hủy")


def cancel_all():
    gr.Info(f"Đã hủy {manager.cancel_all()} job")


def refresh(selected, shown):
    """Cập nhật bảng job và thẻ trạng thái. Trình phát chỉ được vẽ lại khi job đang xem đổi trạng thái,
    để không ngắt nhạc đang phát."""
    job = manager.get(selected)
    signature = f"{job['id']}:{job['status']}" if job else ""
    if signature == shown:
        player, download = gr.update(), gr.update()
    else:
        player = player_data(job)
        zip_path = job["zip"] if job and job["status"] == "done" else None
        download = gr.DownloadButton(value=zip_path, visible=bool(zip_path))
    return [jobs_html(selected), status_html(job), signature, player, download]


def theme_picker():
    def dots(colors):
        return "<span class='dots'>" + "".join(f"<i style='background:{c}'></i>" for c in colors) + "</span>"

    items = "".join(
        f"<button type='button' data-theme='{key}'>{name}{dots(colors)}</button>" for key, name, colors in PALETTES
    )
    return (
        f"<details class='ms-themes'><summary title='Đổi bảng màu'>Màu {dots(PALETTES[0][2])}</summary>"
        f"<div class='list'>{items}</div></details>"
    )


def topbar():
    device = f"GPU · <b>{html.escape(DEVICE)}</b>" if HAS_GPU else "<b>CPU</b> · không thấy GPU CUDA, nên dùng mức Nhanh"
    return (
        "<div id='ms-topbar'><div class='brand'><span class='logo'>"
        "<svg viewBox='0 0 24 24'><path d='M3 10h2v4H3zM7 6h2v12H7zM11 3h2v18h-2zM15 7h2v10h-2zM19 10h2v4h-2z'/></svg>"
        f"</span>Music Split</div><div class='right'>{theme_picker()}<div class='device'>{device}</div></div></div>"
    )


THEME = gr.themes.Base(
    primary_hue="yellow",
    neutral_hue="stone",
    radius_size="md",
    font=[gr.themes.Font(name) for name in ("Inter", "Segoe UI", "system-ui", "sans-serif")],
).set(
    body_background_fill="var(--ms-bg)",
    body_text_color="var(--ms-ink)",
    block_background_fill="var(--ms-panel)",
    block_border_width="0px",
    block_label_background_fill="transparent",
    block_title_text_color="var(--ms-ink)",
    input_background_fill="var(--ms-panel)",
    button_primary_background_fill="var(--ms-accent)",
    button_primary_background_fill_hover="var(--ms-accent-hover)",
    button_primary_text_color="var(--ms-on-accent)",
    color_accent="var(--ms-accent)",
    color_accent_soft="var(--ms-sel)",
    checkbox_background_color_selected="var(--ms-strong)",
    slider_color="var(--ms-strong)",
)
# luôn dùng giao diện sáng để thẻ màu kem không bị đảo màu khi hệ điều hành bật dark mode
FORCE_LIGHT = """() => {
  const url = new URL(location.href);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    location.replace(url.href);
  }
}"""

with gr.Blocks(title="Music Split") as demo:
    # secret cố định để trình duyệt vẫn đọc được job đang xem sau khi khởi động lại app
    selected = gr.BrowserState("", storage_key="music_split_selected_job", secret="music-split-local")
    shown = gr.State("")
    gr.HTML(topbar(), js_on_load=(UI_DIR / "theme.js").read_text(), apply_default_css=False)
    with gr.Row(elem_id="ms-card", equal_height=False):
        with gr.Column(scale=4, min_width=300, elem_classes="ms-col"):
            gr.HTML("<div class='ms-step'>1 · Bài hát</div>")
            audio = gr.Audio(label="Bài hát", type="filepath", sources=["upload"], elem_classes="ms-panel")
            gr.HTML("<div class='ms-step'>2 · Chọn stem</div>")
            output_set = gr.Radio(list(OUTPUT_SETS), value="Đầy đủ", label="Bộ có sẵn", elem_classes="ms-pills")
            stems = gr.CheckboxGroup(
                [(f"{icon}  {label}", stem) for stem, (icon, label) in STEM_INFO.items()],
                value=OUTPUT_SETS["Đầy đủ"],
                label="Chọn stem",
                elem_id="stem-list",
                elem_classes="ms-panel",
            )
            gr.HTML("<div class='ms-step'>3 · Mức độ kỹ</div>")
            preset = gr.Radio(PRESET_CHOICES, value="fast" if not HAS_GPU else "balanced", label="Mức độ kỹ", elem_classes="ms-pills")
            btn = gr.Button("Tách nhạc →", elem_classes="ms-cta")
            with gr.Accordion("Nâng cao", open=False, elem_classes="ms-panel"):
                limit = gr.Slider(1, 4, step=1, value=manager.limit, label="Số job chạy cùng lúc")
        with gr.Column(scale=9, elem_classes="ms-col"):
            status = gr.HTML(status_html(None))
            player = gr.HTML(
                player_data(None),
                html_template="<div class='mp'></div>",
                js_on_load=(UI_DIR / "player.js").read_text(),
                apply_default_css=False,
            )
            download = gr.DownloadButton("Tải tất cả stem (.zip) ↓", visible=False, elem_classes="ms-cta")
            with gr.Column(elem_id="ms-jobs", elem_classes="ms-panel"):
                gr.HTML("<div class='ms-jobs-title'>Danh sách job · bấm vào một dòng để xem</div>")
                table = gr.HTML(jobs_html(""), js_on_load=JOBS_JS, elem_id="ms-jobs-list", apply_default_css=False)
                with gr.Row():
                    cancel_btn = gr.Button("Hủy job đang xem", size="sm", elem_classes="ms-ghost")
                    cancel_all_btn = gr.Button("Hủy tất cả job đang chạy / chờ", size="sm", elem_classes="ms-ghost")

    view = dict(fn=refresh, inputs=[selected, shown], outputs=[table, status, shown, player, download])
    quiet = dict(show_progress="hidden", api_visibility="private")

    output_set.input(lambda name: gr.update() if name == CUSTOM else OUTPUT_SETS[name], output_set, stems, **quiet)
    stems.input(lambda: CUSTOM, None, output_set, **quiet)
    limit.change(manager.set_limit, limit, None, **quiet)
    btn.click(submit, [audio, preset, stems], selected, api_name="submit").then(**view, **quiet)
    table.select(pick_job, None, selected, **quiet).then(**view, **quiet)
    cancel_btn.click(cancel_job, selected, None, api_name="cancel").then(**view, **quiet)
    cancel_all_btn.click(cancel_all, None, None, api_name="cancel_all").then(**view, **quiet)
    gr.Timer(2).tick(**view, show_progress="hidden", api_name="refresh")
    demo.load(lambda: manager.limit, None, limit, **quiet).then(**view, **quiet)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8).launch(
        inbrowser=True,
        allowed_paths=[str(OUTPUT_DIR)],
        theme=THEME,
        css_paths=[UI_DIR / "themes.css", UI_DIR / "style.css"],
        js=FORCE_LIGHT,
    )
