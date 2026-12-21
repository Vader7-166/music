// Trình phát nhiều track cho gr.HTML: chạy trong js_on_load, có sẵn `element`, `props`, `watch`.
// props.value là JSON: {duration, tracks: [{stem, label, icon, url, peaks}], empty?}
let root = element.querySelector(".mp");
let player = null;

const ICON_PLAY = '<svg viewBox="0 0 24 24"><path d="M5 3l16 9-16 9z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24"><path d="M5 3h5v18H5zM14 3h5v18h-5z"/></svg>';
const ICON_SPEAKER =
  '<svg viewBox="0 0 24 24"><path d="M3 9h4l5-4v14l-5-4H3z"/><path class="wave" d="M15.5 8.5a5 5 0 0 1 0 7M18 6a8.5 8.5 0 0 1 0 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><path class="cross" d="M16 9l6 6M22 9l-6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
const ICON_DOWNLOAD =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11M7 10l5 5 5-5M5 20h14"/></svg>';

function fmt(t) {
  t = Math.max(0, Math.floor(t || 0));
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = t % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function drawWave(canvas, peaks, scale, color) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = color;
  const bar = 2;
  const gap = 1;
  const n = Math.max(1, Math.floor(w / (bar + gap)));
  const mid = h / 2;
  for (let i = 0; i < n; i++) {
    const a = Math.floor((i * peaks.length) / n);
    const b = Math.max(a + 1, Math.floor(((i + 1) * peaks.length) / n));
    let p = 0;
    for (let j = a; j < b && j < peaks.length; j++) p = Math.max(p, peaks[j]);
    const amp = Math.max(1, Math.sqrt(p * scale) * (h / 2 - 2));
    ctx.fillRect(i * (bar + gap), mid - amp, bar, amp * 2);
  }
}

function createPlayer(data) {
  const tracks = data.tracks;
  const loudest = Math.max(1e-6, ...tracks.map((t) => Math.max(0, ...t.peaks)));
  root.innerHTML = `
    <div class="mp-top">
      <button class="mp-play" title="Phát / tạm dừng (phím cách)">${ICON_PLAY}</button>
      <span class="mp-time">00:00</span><span class="mp-total">/ ${fmt(data.duration)}</span>
      <div class="mp-all">
        <button type="button" class="mp-on" title="Bật tiếng mọi track, bỏ chế độ nghe riêng (S)">${ICON_SPEAKER}Bật tất cả</button>
        <button type="button" class="mp-off" title="Tắt tiếng mọi track, rồi bật lại track muốn nghe">${ICON_SPEAKER}Tắt tất cả</button>
      </div>
    </div>
    <div class="mp-tracks">
      ${tracks
        .map(
          (t, i) => `
        <div class="mp-track" data-i="${i}">
          <div class="mp-lane">
            <div class="mp-name"><span class="mp-icon">${esc(t.icon)}</span>${esc(t.label)}</div>
            <div class="mp-wave">
              <canvas class="mp-base"></canvas>
              <div class="mp-played"><canvas></canvas></div>
            </div>
            <div class="mp-head"></div>
          </div>
          <div class="mp-ctrl">
            <div class="mp-btns">
              <button class="mp-mute" title="Tắt tiếng">${ICON_SPEAKER}</button>
              <button class="mp-solo" title="Chỉ nghe track này">S</button>
              <a class="mp-dl" href="${esc(t.url)}" download title="Tải file này">${ICON_DOWNLOAD}</a>
            </div>
            <label class="mp-vol" title="Âm lượng">
              <input type="range" min="0" max="100" value="100">
              <span>100</span>
            </label>
          </div>
        </div>`
        )
        .join("")}
    </div>`;

  root.classList.toggle("mp-compact", tracks.length > 3);
  const playBtn = root.querySelector(".mp-play");
  const timeEl = root.querySelector(".mp-time");
  const totalEl = root.querySelector(".mp-total");
  const onBtn = root.querySelector(".mp-on");
  const offBtn = root.querySelector(".mp-off");
  const rows = [...root.querySelectorAll(".mp-track")];
  const state = tracks.map(() => ({ muted: false, solo: false, volume: 1 }));
  const audios = tracks.map((t) => {
    const a = new Audio();
    a.preload = "auto";
    a.src = t.url;
    return a;
  });
  const master = audios[0];
  let duration = data.duration || 0;
  let raf = 0;

  const draw = () => {
    const css = getComputedStyle(document.documentElement);
    const color = css.getPropertyValue("--ms-wave").trim();
    const colorPlayed = css.getPropertyValue("--ms-wave-on").trim();
    rows.forEach((row, i) => {
      drawWave(row.querySelector(".mp-base"), tracks[i].peaks, 1 / loudest, color);
      const played = row.querySelector(".mp-played canvas");
      played.style.width = row.querySelector(".mp-wave").clientWidth + "px";
      drawWave(played, tracks[i].peaks, 1 / loudest, colorPlayed);
    });
  };
  const resize = new ResizeObserver(draw);
  resize.observe(root);
  window.addEventListener("ms-theme", draw);
  draw();

  function applyMix() {
    const anySolo = state.some((s) => s.solo);
    audios.forEach((a, i) => {
      const s = state[i];
      const silent = s.muted || (anySolo && !s.solo);
      a.muted = silent;
      a.volume = s.volume;
      rows[i].classList.toggle("is-silent", silent);
      rows[i].classList.toggle("is-muted", s.muted);
      rows[i].classList.toggle("is-solo", s.solo);
    });
    onBtn.disabled = state.every((s) => !s.muted && !s.solo);
    offBtn.disabled = state.every((s) => s.muted);
  }

  function setAll(muted) {
    state.forEach((s) => {
      s.muted = muted;
      s.solo = false;
    });
    applyMix();
  }

  function paint(t) {
    timeEl.textContent = fmt(t);
    const pct = duration ? Math.min(100, (t / duration) * 100) : 0;
    rows.forEach((row) => {
      row.querySelector(".mp-played").style.width = pct + "%";
      row.querySelector(".mp-head").style.left = pct + "%";
    });
  }

  function tick() {
    const t = master.currentTime;
    // giữ các track khớp nhau: track nào lệch quá 60 ms so với track chính thì kéo về
    audios.forEach((a, i) => {
      if (i && !a.paused && Math.abs(a.currentTime - t) > 0.06) a.currentTime = t;
    });
    paint(t);
    raf = requestAnimationFrame(tick);
  }

  function setPlaying(on) {
    playBtn.innerHTML = on ? ICON_PAUSE : ICON_PLAY;
    root.classList.toggle("is-playing", on);
    cancelAnimationFrame(raf);
    if (on) raf = requestAnimationFrame(tick);
  }

  function play() {
    const t = master.currentTime;
    audios.forEach((a) => {
      a.currentTime = t;
      a.play().catch(() => {});
    });
    setPlaying(true);
  }

  function pause() {
    audios.forEach((a) => a.pause());
    setPlaying(false);
    paint(master.currentTime);
  }

  function seek(t) {
    t = Math.max(0, Math.min(duration || master.duration || 0, t));
    audios.forEach((a) => (a.currentTime = t));
    paint(t);
  }

  master.addEventListener("loadedmetadata", () => {
    if (!duration && isFinite(master.duration)) {
      duration = master.duration;
      totalEl.textContent = "/ " + fmt(duration);
    }
  });
  master.addEventListener("ended", () => {
    pause();
    seek(0);
  });
  playBtn.addEventListener("click", () => (master.paused ? play() : pause()));

  onBtn.addEventListener("click", () => setAll(false));
  offBtn.addEventListener("click", () => setAll(true));

  rows.forEach((row, i) => {
    const lane = row.querySelector(".mp-lane");
    lane.addEventListener("click", (e) => {
      const r = lane.getBoundingClientRect();
      seek(((e.clientX - r.left) / r.width) * duration);
    });
    row.querySelector(".mp-mute").addEventListener("click", () => {
      state[i].muted = !state[i].muted;
      if (state[i].muted) state[i].solo = false;
      applyMix();
    });
    row.querySelector(".mp-solo").addEventListener("click", () => {
      state[i].solo = !state[i].solo;
      if (state[i].solo) state[i].muted = false; // nghe riêng track đang tắt tiếng thì bật nó lên luôn
      applyMix();
    });
    const vol = row.querySelector(".mp-vol input");
    const volText = row.querySelector(".mp-vol span");
    const setVol = () => {
      state[i].volume = vol.value / 100;
      volText.textContent = vol.value;
      vol.parentElement.style.setProperty("--fill", vol.value + "%");
      applyMix();
    };
    vol.addEventListener("input", setVol);
    setVol();
  });

  root.tabIndex = 0;
  const onKey = (e) => {
    if (e.code === "Space" && e.target === root) {
      e.preventDefault();
      master.paused ? play() : pause();
    }
  };
  root.addEventListener("keydown", onKey);

  return {
    destroy() {
      cancelAnimationFrame(raf);
      resize.disconnect();
      window.removeEventListener("ms-theme", draw);
      root.removeEventListener("keydown", onKey);
      audios.forEach((a) => {
        a.pause();
        a.removeAttribute("src");
        a.load();
      });
    },
  };
}

function render() {
  if (player) player.destroy();
  player = null;
  // template có thể vừa được vẽ lại nên phải lấy lại phần tử gốc
  root = element.querySelector(".mp");
  let data = null;
  try {
    data = JSON.parse(props.value || "null");
  } catch (e) {}
  if (!data || !data.tracks || !data.tracks.length) {
    root.innerHTML = `<div class="mp-empty">${esc((data && data.empty) || "Chọn một job đã xong để nghe thử từng stem.")}</div>`;
    return;
  }
  player = createPlayer(data);
}

watch("value", render);
render();
