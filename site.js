const hero = document.querySelector("#hero-video");
const playButton = document.querySelector("#hero-play");
const cutLink = document.querySelector("#toggle-cut");
const cutLabel = document.querySelector("#cut-label");
const goals = Array.from(document.querySelectorAll(".goals li"));
const library = document.querySelector("#library-video");
let highlights = true;

function resetHeroControls() {
  playButton.hidden = false;
  playButton.lastChild.textContent = highlights ? " Play highlights" : " Play full recording";
  hero.controls = false;
}
resetHeroControls();

async function startHero() {
  playButton.hidden = true;
  hero.controls = true;
  try {
    await hero.play();
  } catch {
    hero.controls = true;
  }
}
playButton.addEventListener("click", startHero);
hero.addEventListener("play", () => library.pause());
hero.addEventListener("ended", () => {
  goals.forEach(goal => goal.classList.remove("active"));
  resetHeroControls();
});
hero.addEventListener("timeupdate", () => {
  const t = hero.currentTime;
  const i = t < 4 ? 0 : t < 8 ? 1 : t < 12 ? 2 : 3;
  goals.forEach((goal, n) => goal.classList.toggle("active", highlights && !hero.ended && t > 0 && i === n));
});
cutLink.addEventListener("click", event => {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  highlights = !highlights;
  hero.src = highlights ? "media/e9-highlights.mp4" : "media/e9.mp4";
  hero.setAttribute("aria-label", highlights ? "E9 highlights" : "Full E9 recording with task and action annotations");
  cutLabel.textContent = highlights ? "Highlights · 20 s" : "Full recording · 51 s";
  cutLink.textContent = highlights ? "Full recording · 51 s ↗" : "Watch highlights · 20 s ↗";
  cutLink.href = highlights ? "media/e9.mp4" : "media/e9-highlights.mp4";
  startHero();
});

const selector = document.querySelector("#case");
function updateCase() {
  const item = selector.selectedOptions[0];
  const path = "media/" + item.value + ".webp";
  const plot = document.querySelector("#case-plot");
  plot.src = path;
  plot.alt = "Trajectory comparison. " + item.dataset.instruction + " " + item.dataset.scores;
  document.querySelector("#case-link").href = path;
  document.querySelector("#instruction").textContent = "“" + item.dataset.instruction + "”";
  document.querySelector("#case-caption").textContent = item.dataset.scores;
}
selector.addEventListener("change", updateCase);
updateCase();

library.addEventListener("play", () => hero.pause());
const episodes = document.querySelectorAll(".episode");
for (const link of episodes) {
  link.addEventListener("click", async event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    episodes.forEach(item => item.removeAttribute("aria-current"));
    link.setAttribute("aria-current", "true");
    const label = link.querySelector("span").textContent + " · " + link.dataset.label;
    document.querySelector("#library-caption").textContent = label;
    library.setAttribute("aria-label", label + ", full recording");
    library.poster = "media/" + link.dataset.id + ".webp";
    library.src = link.href;
    try {
      await library.play();
    } catch {
      library.controls = true;
    }
  });
}
