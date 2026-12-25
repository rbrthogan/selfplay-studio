const video = document.querySelector("video");
const play = document.querySelector(".play");
const chapters = [...document.querySelectorAll(".chapters a")];
const startTime = (link) => Number(link.hash.split("=")[1]);

function showControls() {
  video.controls = true;
  play.hidden = true;
  document.querySelector(".screen").classList.remove("ready");
}

function highlightChapter() {
  const active = chapters.filter((link) => startTime(link) <= video.currentTime).pop();
  for (const link of chapters) {
    if (link === active && !video.ended) link.setAttribute("aria-current", "time");
    else link.removeAttribute("aria-current");
  }
}

async function start(seconds) {
  showControls();
  try {
    video.currentTime = seconds;
    await video.play();
  } catch (error) {
    if (error.name !== "AbortError") document.querySelector("#fallback").hidden = false;
  }
}

if (video.canPlayType("video/mp4")) {
  video.controls = false;
  play.hidden = false;
  const screen = document.querySelector(".screen");
  screen.classList.add("ready");
  screen.addEventListener("click", () => {
    if (play.hidden) return;
    start(0);
    video.focus({ preventScroll: true });
  });
  for (const link of chapters) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      start(startTime(link));
      if (video.getBoundingClientRect().top < 0) video.scrollIntoView({ block: "center" });
    });
  }
  video.addEventListener("timeupdate", highlightChapter);
  video.addEventListener("ended", highlightChapter);
  video.addEventListener("playing", () => {
    showControls();
    document.querySelector("#fallback").hidden = true;
  });
  video.addEventListener("error", () => {
    showControls();
    document.querySelector("#fallback").hidden = false;
  });
}

const picker = document.querySelector("fieldset");
const rows = [...document.querySelectorAll("[data-scores]")];
// Hold the axis fixed across all model sizes, including scores above Go XL.
const maximum = Math.max(1, ...rows.flatMap((row) => row.dataset.scores.split(",").map(Number)));
document.querySelector("table").style.setProperty("--axis-max", Math.ceil(maximum * 2) / 2);
function showTier() {
  const tier = picker.querySelector(":checked");
  for (const row of rows) {
    const score = row.dataset.scores.split(",")[tier.value];
    row.querySelector("i").style.setProperty("--score", score);
    row.lastElementChild.title = score;
    row.lastElementChild.textContent = Number(score).toFixed(3);
  }
  document.querySelector("caption").textContent =
    tier.nextElementSibling.textContent + " model scores relative to Go 9×9 XL";
}
picker.hidden = false;
picker.addEventListener("change", showTier);
showTier();
