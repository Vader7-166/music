// Bộ chọn bảng màu ở thanh trên cùng, chạy trong js_on_load của gr.HTML. Lựa chọn được nhớ trong trình duyệt.
const KEY = "music_split_theme";
const picker = element.querySelector(".ms-themes");
const options = [...picker.querySelectorAll("button[data-theme]")];

function apply(name) {
  const option = options.find((o) => o.dataset.theme === name) || options[0];
  document.documentElement.dataset.msTheme = option.dataset.theme;
  options.forEach((o) => o.setAttribute("aria-pressed", String(o === option)));
  picker.querySelector("summary .dots").innerHTML = option.querySelector(".dots").innerHTML;
  // waveform vẽ bằng canvas nên không tự đổi màu theo CSS
  window.dispatchEvent(new Event("ms-theme"));
}

let saved = null;
try {
  saved = localStorage.getItem(KEY);
} catch (e) {}
apply(saved);

options.forEach((o) =>
  o.addEventListener("click", () => {
    apply(o.dataset.theme);
    try {
      localStorage.setItem(KEY, o.dataset.theme);
    } catch (e) {}
    picker.open = false;
  })
);
document.addEventListener("click", (e) => {
  if (!picker.contains(e.target)) picker.open = false;
});
picker.addEventListener("keydown", (e) => {
  if (e.key === "Escape") picker.open = false;
});
