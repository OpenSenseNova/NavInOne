const dialog = document.querySelector("#robot-player");
const video = dialog.querySelector("video");
const videoTitle = document.querySelector("#video-title");
const videoInstruction = document.querySelector("#video-instruction");
let activeEpisode;

if (typeof dialog.showModal === "function") {
  document.querySelectorAll(".episode").forEach(episode => {
    episode.setAttribute("aria-haspopup", "dialog");
    episode.addEventListener("click", event => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
        return;
      }

      event.preventDefault();
      activeEpisode = episode;
      videoTitle.textContent = episode.querySelector(".episode-label").textContent.trim();
      videoInstruction.textContent = episode.dataset.instruction;
      video.poster = episode.querySelector("img").src;
      video.src = episode.href;
      dialog.showModal();
      video.play().catch(() => {
        // The native Play control remains available if playback cannot start.
      });
    });
  });

  dialog.addEventListener("close", () => {
    if (dialog.open) return;

    video.pause();
    video.removeAttribute("src");
    video.removeAttribute("poster");
    video.load();
    activeEpisode?.focus();
  });
}

const qaSelect = document.querySelector("#qa-select");
const qaExamples = document.querySelectorAll(".qa-example");

function showSelectedExample() {
  qaExamples.forEach(example => {
    example.hidden = example.id !== qaSelect.value;
  });
}

qaSelect.addEventListener("change", showSelectedExample);
showSelectedExample();
qaSelect.closest(".qa-picker").hidden = false;
