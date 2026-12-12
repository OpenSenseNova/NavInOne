import {createHarness, setupCorrection} from './demo-harness.js';

// This player is independent of the real-robot video dialog.
const panel = document.querySelector('.replay');
const find = selector => panel.querySelector(selector);
const stage = find('.replay-stage');
const poster = find('.replay-poster');
const loadButton = find('.load-replay');
const resetButton = find('[data-reset]');
const expandButton = find('[data-expand]');
const action = find('[data-action]');
const playButton = find('[data-play]');
const retryVideo = find('[data-retry-video]');
const speed = find('select');
const slider = find('input');
const counter = find('output');
const message = find('.replay-message');
const goals = [...panel.querySelectorAll('.replay-goals button')];
let harness, insert, decisionRequest, introShown=false;
let previewExploration=false;
// Hold the completed illustration before it folds back into the replay.
// Durations are in milliseconds. The source video and step timestamps never change.
const cues=new Map([[0,{motion:3000,at:.67,hold:2200}]]);
async function getDecisions() {
  if(!decisionRequest) decisionRequest=fetch('media/demo/decisions.json').then(r=>{
    if(!r.ok) throw new Error(r.status);
    return r.json();
  }).catch(error=>{ decisionRequest=null; throw error; });
  return decisionRequest;
}
const actions = { reset: 'Start', turn_left: 'Turn left', turn_right: 'Turn right', move_forward: 'Forward', stop: 'Stop' };
const views = new Map([['front', find('video')]]);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let video = views.get('front');
let data, scene, frameRequest;
let floor = 0, step = 0, currentView = 'front';
let switchId = 0, pendingTime = 0, resumeAfterSwitch = false;
const sources = new Map();

function selectChoice(attribute, value) {
  for (const choice of panel.querySelectorAll('[data-' + attribute + ']')) {
    choice.setAttribute('aria-pressed', choice.dataset[attribute] === String(value));
  }
}

function setFloor(value) {
  floor = value;
  scene?.setFloor(value);
  selectChoice('floor', value);
}

// At a decision boundary, hold the last observation until the recorded
// comparison or STOP check completes. Video timestamps remain unchanged.
function beginInsert(index, resume) {
  video.pause();
  cancelAnimationFrame(frameRequest);
  const before=Math.max(0,index-1);
  if (floor && !scene.containsStep(before)) setFloor(0);
  seek(before);
  insert={index,resume,elapsed:0,paint:harness.begin(index),running:true};
  if(!index) introShown=true;
  updatePlayButton();
  runInsert();
}
function runInsert() {
  const clip=insert;
  const {motion,at,hold}=cues.get(clip.index);
  clip.running=true;
  clip.last=performance.now();
  function paint(now) {
    if(clip!==insert || !clip.running) return;
    // Keep the visual explanations legible even on a fast walkthrough.
    clip.elapsed+=Math.max(0,now-clip.last)*Math.min(1.5,Number(speed.value));
    clip.last=now;
    const held=Math.min(hold,Math.max(0,clip.elapsed-motion*at));
    if(motion) clip.paint(Math.min(1,(clip.elapsed-held)/motion));
    if(clip.elapsed<motion+hold) {
      clip.frame=requestAnimationFrame(paint);
      return;
    }
    // Keep the last exploration frame paused. Play then continues at the next action.
    if(previewExploration) {
      previewExploration=false;
      return pause();
    }
    clearInsert();
    seek(clip.index,true);
    if(clip.resume) play();
  }
  paint(clip.last);
  updatePlayButton();
}
function clearInsert() {
  if(!insert) return;
  cancelAnimationFrame(insert.frame);
  insert=null;
  harness.clear();
  delete slider.dataset.current;
}
function pause() {
  resumeAfterSwitch=false;
  video.pause();
  if(insert) {
    insert.running=false;
    cancelAnimationFrame(insert.frame);
  }
  if(data) updatePlayButton();
}
function locate(index, name, automatic=false) {
  if(!scene) return;
  if(!automatic) pause();
  if(!scene.containsStep(index)) setFloor(0);
  scene.locate(index,name);
}
function showStep(index, fraction = 0, animate = false) {
  step = index;
  const current = data.steps[step];
  scene?.update(step, fraction);
  if (slider.dataset.current === String(step)) return;
  slider.dataset.current = slider.value = step;
  harness.update(step,animate);
  counter.textContent = 'Step ' + step + ' / ' + slider.max;
  slider.setAttribute('aria-valuetext', counter.textContent + ', ' + actions[current.action]);
  const stop = data.goals.find(g => g.step === step);
  action.textContent = stop ? 'Stop · Verified' : actions[current.action];
  action.title = stop ? 'Stop verification over ' + stop.window + ' steps: ' + stop.verification : '';
  goals.forEach((button,i) => {
    const done = step >= data.goals[i].step;
    const active = !done && (!i || step > data.goals[i-1].step);
    if (active) button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
    button.classList.toggle('done', done);
    button.querySelector('span').textContent = done ? '✓' : '';
    const label = data.goals[i].name + ' · Step ' + data.goals[i].step;
    button.title = 'Jump to ' + label;
    button.setAttribute('aria-label', label + (done ? ', completed' : active ? ', current' : ''));
  });
}

// The video is the clock, including the extra frames held at each verified stop.
function sync() {
  if(insert) return;
  const frame = video.currentTime * data.fps;
  let i = step;
  while (i > 0 && data.steps[i].frame > frame + .001) i--;
  while (data.steps[i+1]?.frame <= frame + .001) i++;
  if (!video.paused && i>step) {
    for(let n=step+1;n<=i;n++) {
      if(cues.has(n)) return beginInsert(n,true);
    }
  }
  const next = data.steps[i+1];
  const part = !next || reducedMotion.matches ? 0 : Math.max(0, 1 - (next.frame-frame)/(data.fps/4));
  showStep(i, part, true);
}

function updatePlayButton() {
  const state = insert ? (insert.running?'Pause':'Play') : video.ended || (video.paused && step === data.steps.length-1) ? 'Replay' : video.paused ? 'Play' : 'Pause';
  playButton.setAttribute('aria-label', state);
  playButton.title = state;
  playButton.querySelector('path').setAttribute('d', {
    Play: 'M6 3v18l15-9z', Pause: 'M5 3h5v18H5zM14 3h5v18h-5z',
    Replay: 'M4 4v7h7L8 8a6 6 0 1 1-1.7 6H3.2A9 9 0 1 0 6 6z'
  }[state]);
}

function tick() {
  if (!video.seeking) sync();
  if (!video.paused) frameRequest = requestAnimationFrame(tick);
}

function seek(index, animate=false) {
  const target = Math.min(data.steps.length-1, Math.max(0,index));
  const point = data.steps[target];
  pendingTime = point.frame / data.fps;
  if (video.hasAttribute('src')) video.currentTime = pendingTime;
  showStep(target,0,animate);
  updatePlayButton();
}
function jump(index) {
  clearInsert();
  pause();
  previewExploration=false;
  if (!data.steps[index]) return;
  if(!index) introShown=false;
  if (floor && !scene.containsStep(index)) setFloor(0);
  seek(index);
}
function play() {
  const source = video;
  if(!source.hasAttribute('src')) {
    resumeAfterSwitch=true;
    return;
  }
  source.play().catch(error => {
    if (source !== video || error.name === 'AbortError') return;
    updatePlayButton();
    if (source.error) retryVideo.hidden = false;
  });
}
// A static server may ignore Range. In that case buffer this view once so that
// jumping straight to a stop still works before sequential playback reaches it.
async function cameraSource(view) {
  const url = 'media/demo/' + view + '.mp4';
  const response = await fetch(url, {headers: {Range: 'bytes=0-1'}});
  if (response.status === 206) return url;
  if (!response.ok) throw new Error(response.status);
  return URL.createObjectURL(await response.blob());
}

async function connectCamera(view, retry = false) {
  if (!retry && video.hasAttribute('src') && view === currentView) return;
  const id = ++switchId;
  if (video.hasAttribute('src') && !video.error) {
    resumeAfterSwitch = !insert && !video.paused;
    pendingTime = video.ended ? data.steps[step].frame/data.fps : video.currentTime;
  }
  video.pause();
  cancelAnimationFrame(frameRequest);
  video.hidden = true;
  if (!views.has(view)) {
    const camera = document.createElement('video');
    camera.muted = camera.playsInline = true;
    camera.setAttribute('aria-label', view + ' view from the recorded poses');
    find('.rgb-frame').prepend(camera);
    views.set(view, camera);
  }
  video = views.get(view);
  currentView = view;
  selectChoice('view', view);
  video.hidden = false;
  retryVideo.hidden = true;
  if (!video.dataset.connected) {
    const source = video;
    source.dataset.connected = 'true';
    source.addEventListener('play', () => {
      if (source !== video) return;
      cancelAnimationFrame(frameRequest);
      updatePlayButton();
      tick();
    });
    source.addEventListener('pause', () => {
      if (source !== video || !source.paused) return;
      cancelAnimationFrame(frameRequest);
      updatePlayButton();
    });
    source.addEventListener('seeked', () => {
      if (source === video && !source.seeking) sync();
    });
    source.addEventListener('ended', () => {
      if (source !== video) return;
      showStep(data.steps.length-1);
      updatePlayButton();
    });
    source.addEventListener('error', () => {
      if (source === video) {
        retryVideo.hidden = false;
        playButton.disabled = true;
      }
    });
    source.preload = 'auto';
  }
  if (retry || video.error) {
    sources.delete(view);
    video.removeAttribute('src');
  }
  if (!video.hasAttribute('src')) {
    playButton.disabled = true;
    find('.rgb-frame').setAttribute('aria-busy','true');
    if (!sources.has(view)) sources.set(view,cameraSource(view));
    try {
      const url = await sources.get(view);
      if (id !== switchId) return;
      video.src = url;
    } catch {
      if (id === switchId) {
        retryVideo.hidden = false;
        find('.rgb-frame').removeAttribute('aria-busy');
      }
      return;
    }
  }
  find('.rgb-frame').removeAttribute('aria-busy');
  playButton.disabled = false;
  video.playbackRate = Number(speed.value);
  video.currentTime = pendingTime;
  if (resumeAfterSwitch && !insert) play();
  updatePlayButton();
}

function fallback() {
  scene?.dispose();
  scene = null;
  floor = 0;
  poster.hidden = false;
  find('[data-floors]').hidden = resetButton.hidden = true;
  message.textContent = 'Showing the full route while 3D is unavailable.';
  loadButton.querySelector('span').textContent = 'Retry 3D view';
  loadButton.hidden = false;
}

async function load() {
  loadButton.disabled = true;
  loadButton.querySelector('span').textContent = 'Loading…';
  message.textContent = '';
  if (!data) {
    try {
      const [result,decisions] = await Promise.all([fetch('media/demo/trajectory.json'),getDecisions()]);
      if (!result.ok) throw new Error(result.status);
      const record = await result.json();
      if (record.episode !== 'batch_2_episode_35' || record.steps?.length !== 456 || record.goals?.length !== 3)
        throw new Error('Unexpected episode');
      if (decisions.nodes?.length!==14 || decisions.chunks?.length!==92) throw new Error('Unexpected decisions');
      data = {...record,decisions};
      for (const m of decisions.matches) cues.set(m.step,{motion:2800,at:.66,hold:1800});
      for (const g of record.goals) cues.set(g.step,{motion:2500,at:.82,hold:1700});
    } catch {
      message.textContent = 'The navigation record could not be loaded.';
      loadButton.querySelector('span').textContent = 'Retry';
      loadButton.disabled = false;
      return;
    }
    slider.max = data.steps.length-1;
    for(const name of ['history','panorama','verify']) {
      const image=new Image();
      image.src='media/demo/'+name+'.webp';
    }
    harness=createHarness(panel,data,locate,reducedMotion);
    cues.set(harness.explorationEnd+1,{motion:0,at:0,hold:1800});
    find('.replay-bar').hidden = find('[data-cameras]').hidden = false;
    goals.forEach((button,i) => {
      button.disabled = false;
      button.addEventListener('click', () => jump(data.goals[i].step));
    });
    connectCamera('front');
    showStep(0);
    panel.scrollIntoView({block:'nearest'});
  }
  try {
    const {createScene} = await import('./demo-scene.js');
    scene = await createScene(stage, data, jump, fallback);
    scene.update(step, 0);
    floor = 0;
    selectChoice('floor', floor);
    poster.hidden = loadButton.hidden = true;
    find('[data-floors]').hidden = resetButton.hidden = false;
  } catch (error) {
    console.warn('3D scene unavailable',error);
    fallback();
  } finally {
    loadButton.disabled = false;
    (playButton.disabled ? panel : playButton).focus({preventScroll:true});
  }
}

setupCorrection(panel,getDecisions,pause);
for (const button of document.querySelectorAll('[data-preview]')) {
  button.addEventListener('click',async()=>{
    if(loadButton.disabled) return;
    if(!data) await load();
    if(!data) return;
    const n=Number(button.dataset.preview);
    panel.scrollIntoView({block:'nearest'});
    // Short screens may fit only the scene or the panorama comparison at once.
    find(n===3 ? '.replay-info' : '.replay-caption').scrollIntoView({block:'nearest'});
    jump(0);
    setFloor(0);
    if(n===2) {
      introShown=true;
      previewExploration=true;
      seek(1);
      play();
    } else {
      beginInsert(n===1 ? 0 : n===3 ? data.decisions.matches[0].step : data.goals[0].step,false);
    }
    playButton.focus({preventScroll:true});
  });
}
loadButton.addEventListener('click',load);
resetButton.addEventListener('click', () => setFloor(0));
retryVideo.addEventListener('click', () => connectCamera(currentView,true));
find('[data-floors]').addEventListener('click', e => {
  if (e.target.dataset.floor) setFloor(Number(e.target.dataset.floor));
});
find('[data-cameras]').addEventListener('click', e => {
  if (e.target.dataset.view) connectCamera(e.target.dataset.view);
});
playButton.addEventListener('click', () => {
  if (insert) return insert.running ? pause() : runInsert();
  if (!video.paused) return pause();
  if (step === data.steps.length-1) jump(0);
  if (step===0 && !introShown) return beginInsert(0,true);
  play();
});
speed.addEventListener('change', () => { video.playbackRate = Number(speed.value); });
slider.addEventListener('input', () => jump(Number(slider.value)));
panel.addEventListener('keydown', e => {
  if(e.target.closest('dialog')) return;
  if (e.key === 'Escape' && panel.classList.contains('expanded')) collapse();
  if (!data || e.target === speed || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    jump(step + (e.key === 'ArrowLeft' ? -1 : 1));
  }
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden) pause();
});

function expand(on) {
  panel.classList.toggle('expanded', on);
  expandButton.setAttribute('aria-pressed',on);
  expandButton.title = expandButton.querySelector('span').textContent = on ? 'Collapse' : 'Expand';
  expandButton.setAttribute('aria-label',expandButton.title + ' replay');
  expandButton.querySelector('path').setAttribute('d',on ?
    'M4 9h5V4m6 0v5h5M4 15h5v5m6 0v-5h5' : 'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5');
}
function collapse() {
  if (document.fullscreenElement === panel) document.exitFullscreen();
  expand(false);
  expandButton.focus({preventScroll:true});
}
expandButton.addEventListener('click', async () => {
  if (panel.classList.contains('expanded')) return collapse();
  expand(true);
  try { await panel.requestFullscreen?.(); } catch { /* CSS expansion on mobile */ }
});
document.addEventListener('fullscreenchange',() => {
  if (!document.fullscreenElement) expand(false);
});
