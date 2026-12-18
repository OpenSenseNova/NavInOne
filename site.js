// The links in Home are the single source for released resources.
for (const link of document.querySelectorAll('.resource-button')) {
  const source = link.dataset.resource ? document.getElementById(link.dataset.resource) : link;
  if (!source.getAttribute('href')?.trim()) continue;
  link.href = source.href;
  link.removeAttribute('role');
  link.removeAttribute('aria-disabled');
}

function setupProjectVideo() {
  const link = document.querySelector('#resource-video');
  const dialog = document.querySelector('#project-video');
  if (!dialog.showModal) return; // Keep the direct MP4 link as a fallback.
  const video = dialog.querySelector('video');
  link.setAttribute('aria-haspopup', 'dialog');
  link.setAttribute('aria-controls', dialog.id);
  link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    dialog.showModal();
    if (!video.src) {
      video.poster = video.dataset.poster;
      video.src = link.href;
    }
    video.play().catch(() => {}); // The native controls remain available.
  });
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', () => video.pause());
}

function setupInsights() {
  const section = document.querySelector('#insights');
  const panels = [...section.querySelectorAll('.insight')];
  const compact = matchMedia('(max-width: 759px)');
  const tabs = document.createElement('div');
  tabs.className = 'insight-tabs';
  tabs.setAttribute('role', 'tablist');
  tabs.setAttribute('aria-label', 'Insights');
  section.prepend(tabs);
  let selected = 0;

  const buttons = panels.map((panel, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'insight-toggle';
    button.id = 'topic-' + i;
    panel.id = 'insight-' + i;
    button.setAttribute('aria-controls', panel.id);
    panel.setAttribute('aria-labelledby', button.id);
    const number = document.createElement('span');
    number.textContent = String(i + 1).padStart(2, '0');
    button.append(number, panel.dataset.topic);
    button.addEventListener('click', () => {
      selected = compact.matches && selected === i ? -1 : i;
      show();
      // Closing a preceding panel can move the new heading above the sticky nav.
      if (compact.matches && selected === i) {
        button.scrollIntoView({block: 'nearest'});
      }
    });
    return button;
  });

  function show() {
    panels.forEach((panel, i) => {
      panel.hidden = selected !== i;
      const button = buttons[i];
      if (compact.matches) {
        button.setAttribute('aria-expanded', String(i === selected));
      } else {
        button.setAttribute('aria-selected', String(i === selected));
        button.tabIndex = i === selected ? 0 : -1;
      }
    });
  }

  // Reuse the same controls and evidence for tabs and inline mobile disclosures.
  function layout() {
    const inline = compact.matches;
    tabs.hidden = inline;
    if (!inline && selected < 0) selected = 0;
    panels.forEach((panel, i) => {
      const button = buttons[i];
      if (inline) {
        button.removeAttribute('role');
        button.removeAttribute('aria-selected');
        button.removeAttribute('tabindex');
        panel.removeAttribute('tabindex');
        panel.setAttribute('role', 'region');
        panel.before(button);
      } else {
        button.removeAttribute('aria-expanded');
        button.setAttribute('role', 'tab');
        panel.setAttribute('role', 'tabpanel');
        panel.tabIndex = 0;
        tabs.append(button);
      }
    });
    show();
  }
  tabs.addEventListener('keydown', event => {
    const last = buttons.length - 1;
    const index = {
      ArrowLeft: selected === 0 ? last : selected - 1,
      ArrowRight: selected === last ? 0 : selected + 1,
      Home: 0, End: last
    }[event.key];
    if (index === undefined) return;
    event.preventDefault();
    selected = index;
    show();
    buttons[selected].focus();
  });
  compact.addEventListener('change', layout);
  layout();
}

function setupGallery() {
  const root = document.querySelector('.gallery');
  const stage = root.querySelector('.gallery-stage');
  const player = root.querySelector('.gallery-player');
  const video = player.querySelector('video');
  const replay = player.querySelector('button');
  const previous = root.querySelector('.previous');
  const next = root.querySelector('.next');
  const episodes = [...document.querySelectorAll('.episode')];
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let current = 0;
  let visible = false;
  let autoPlay = false;

  // Track whether the viewer paused the video independently of scrolling.
  function updatePlayback() {
    if (!visible || document.hidden) {
      video.pause();
    } else if (autoPlay && video.paused && !video.ended) {
      // A blocked autoplay still leaves the native controls available.
      video.play().catch(() => {});
    }
  }
  video.addEventListener('pause', () => {
    if (visible && !document.hidden && video.paused && video.readyState > 0) autoPlay = false;
  });
  video.addEventListener('play', () => {
    replay.hidden = true;
    autoPlay = !reducedMotion.matches;
  });
  video.addEventListener('ended', () => {
    autoPlay = false;
    replay.hidden = false;
  });
  replay.addEventListener('click', () => {
    video.currentTime = 0;
    video.play().catch(() => {});
    video.focus({preventScroll: true});
  });
  document.addEventListener('visibilitychange', updatePlayback);
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) {
      autoPlay = false;
      video.pause();
    }
  });

  const offset = n => (current + n + episodes.length) % episodes.length;
  function preview(button, index, title) {
    const episode = episodes[index];
    button.querySelector('img').src = episode.querySelector('img').src;
    button.setAttribute('aria-label', title + ', ' + episode.querySelector('.episode-label').textContent);
  }
  function selectEpisode(direction) {
    current = offset(direction);
    const episode = episodes[current];
    const label = episode.querySelector('.episode-label');
    const instruction = episode.dataset.instruction.replace(/\btv\b/g, 'TV');
    root.querySelector('.episode-label').replaceWith(label.cloneNode(true));
    root.querySelector('#episode-instruction').textContent =
      instruction[0].toUpperCase() + instruction.slice(1) + '.';
    root.querySelector('.gallery-meta span').textContent =
      [current + 1, episodes.length].map(n => String(n).padStart(2, '0')).join(' / ');
    root.querySelector('.gallery-meta a').href = episode.href;
    preview(previous, offset(-1), 'Previous episode');
    preview(next, offset(1), 'Next episode');

    video.pause();
    replay.hidden = true;
    player.style.aspectRatio = '768 / ' + episode.dataset.height;
    video.setAttribute('aria-label', label.textContent);
    video.poster = episode.querySelector('img').src;
    video.src = episode.href;
    autoPlay = !reducedMotion.matches;
    updatePlayback();
    if (direction && !reducedMotion.matches) {
      player.animate([{opacity: 0.65, transform: 'translateX(' + direction * 16 + 'px)'}, {}],
        {duration: 220, easing: 'ease-out'});
    }
  }

  previous.addEventListener('click', () => selectEpisode(-1));
  next.addEventListener('click', () => selectEpisode(1));
  root.addEventListener('keydown', event => {
    if (event.target === video || event.altKey || event.ctrlKey || event.metaKey) return;
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    selectEpisode(event.key === 'ArrowRight' ? 1 : -1);
  });

  let touch;
  stage.addEventListener('touchstart', event => {
    touch = event.touches.length === 1 ? event.touches[0] : null;
    // Leave the seek bar and native controls to the player.
    if (event.target === video && touch && touch.clientY > video.getBoundingClientRect().bottom - 58) touch = null;
  }, {passive: true});
  stage.addEventListener('touchcancel', () => { touch = null; });
  stage.addEventListener('touchend', event => {
    if (!touch) return;
    const dx = event.changedTouches[0].clientX - touch.clientX;
    const dy = event.changedTouches[0].clientY - touch.clientY;
    touch = null;
    if (Math.abs(dx) < 40 || Math.abs(dx) < Math.abs(dy) * 1.5) return;
    if (event.cancelable) event.preventDefault();
    selectEpisode(dx < 0 ? 1 : -1);
  }, {passive: false});

  selectEpisode(0);
  root.hidden = false;
  document.querySelector('.robot-grid').hidden = true;
  const observer = new IntersectionObserver(entries => {
    // A quick scroll can queue several crossings before the next paint.
    visible = entries[entries.length - 1].intersectionRatio >= 0.6;
    updatePlayback();
  }, {threshold: [0, 0.6]});
  observer.observe(player);
}

function setupCitation() {
  const code = document.querySelector('#bibtex');
  if (!code.textContent.trim()) return;
  const button = document.querySelector('#copy-bibtex');
  button.hidden = false;
  let timer;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent.trim());
      button.textContent = 'Copied';
    } catch {
      window.getSelection().selectAllChildren(code);
      button.textContent = 'Select and copy';
    }
    clearTimeout(timer);
    timer = setTimeout(() => { button.textContent = 'Copy BibTeX'; }, 2000);
  });
}

setupProjectVideo();
setupInsights();
setupGallery();
setupCitation();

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
