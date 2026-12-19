import {cameraRoiSegments} from './roi_visibility.mjs';
import {bodyVisible, obstacles} from '/map_visualization/physics.mjs';
import {drawCylinder} from './cylinder.mjs';

const $=id=>document.getElementById(id);
let scene,state,renderedKey='',rendering=false,lastPeople=[];
let renderedGeneration;
let sceneRevision, datasetPending=false, cachePending=false;
let refreshedOnOpen = false;
let shownDatasetRoot, shownCacheDirectory, datasetListKey, sourceListKey;
let clockAnchor=0, clockAnchorAt=performance.now();
let selectedPerson = -1, focusedCamera = null;
const predictionKey = value => value?.latest
  ? `${value.scene_revision}:${value.generation}:${value.latest.frame}` : null;
function resetPersonSelection() {
  if (selectedPerson === -1) return;
  selectedPerson = -1;
  drawCameras();
  drawBev();
}
function acceptState(value){
  if (state && value.scene_revision < state.scene_revision) return;
  if (value.phase === 'error' && state?.phase !== 'error') openMenu($('settings-menu'));
  state=value;clockAnchor=value.playhead_s||0;clockAnchorAt=performance.now();
  if (value.phase !== 'paused' || predictionKey(value) !== displayedPrediction) resetPersonSelection();
}
let displayedPrediction = null;
const cards=new Map();
const formatTime=t=>{const m=Math.floor(t/60),s=Math.floor(t%60),ms=Math.floor((t%1)*1000);return `${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}.${String(ms).padStart(3,'0')}`};
const fixed=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—';
async function api(path,body){const r=await fetch('/api/'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const data=await r.json();if(!r.ok)throw Error(data.error||r.statusText);return data;}
let cameraPending = false;
let mp4OptionsPending = false;
let backendPending = false;
let controlError = '';

async function action(path, body={}) {
  if (path === 'resume' || path === 'benchmark') resetPersonSelection();
  const scenarioAction = path.startsWith('scenarios/');
  const setupAction = path === 'datasets/scan' && $('dataset-setup').open;
  controlError = '';
  if (scenarioAction) $('scenario-error').hidden = true;
  try {
    acceptState(await api(path, {...body, scene_revision:state?.scene_revision}));
    updateControls();
    await syncScene();
    return true;
  } catch (error) {
    const message = setupAction ? $('dataset-setup-error') : scenarioAction ? $('scenario-error') : $('message');
    message.textContent = error.message;
    message.hidden = false;
    if (!setupAction) {
      if (!scenarioAction) controlError = error.message;
      openMenu($(scenarioAction ? 'scenario-menu' : 'settings-menu'));
    }
    return false;
  }
}

function makeCards() {
  for (const cam of scene.cameras) {
    const div = document.createElement('div');
    div.className = 'camera-card';
    div.dataset.name = cam.name;
    div.title = 'Double-click to focus this view / restore layout';
    div.addEventListener('dblclick', event => {
      if (event.target.closest('button')) return;
      focusedCamera = focusedCamera === cam.id ? null : cam.id;
      document.querySelector('.workspace').classList.toggle('focused', focusedCamera !== null);
      for (const [id, card] of cards) card.div.classList.toggle('focused-camera', id === focusedCamera);
    });
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 360;
    const tag = document.createElement('span');
    tag.className = 'camera-tag';
    tag.textContent = cam.name.replace('Cam', 'C');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'camera-toggle';
    button.dataset.camera = cam.id;
    button.textContent = 'Off';
    button.disabled = true;
    button.onclick = async () => {
      const selected = state.selected.includes(cam.id)
        ? state.selected.filter(id => id !== cam.id)
        : [...state.selected, cam.id];
      cameraPending = true;
      updateCameraButtons();
      try {
        await action('config', {cameras: selected});
      } finally {
        cameraPending = false;
        updateCameraButtons();
      }
    };
    div.append(canvas, tag, button);
    $('cameras').append(div);
    cards.set(cam.id, {div, canvas, button, image: null});
  }
  drawCameras();
  drawBev([]);
}

function checkpointLabel(name) {
  // A model that has only its .onnx file is labelled like the .pt it was exported from.
  if (name.endsWith('.onnx')) return `${checkpointLabel(name.slice(0, -5) + '.pt')} · ONNX`;
  const wave = /^(bevnet|mvdet|mvdetr)_wave_(meanmax_)?(s4test|full|80-20|drop60|drop60_aabl_pl|drop60_aabl|drop60_pl)(?:_e(\d+))?\.pt$/.exec(name);
  if (wave) {
    const model = {bevnet: 'BEVNet', mvdet: 'MVDet', mvdetr: 'MVDeTr'}[wave[1]] + (wave[2] ? ' mean/max' : '');
    const detail = {
      s4test: 'S4 test', full: '80/20 · full labels', '80-20': '80/20',
      drop60: '80/20 · drop 60%', drop60_aabl_pl: '80/20 · drop 60% + AABL/PL',
      drop60_aabl: '80/20 · drop 60% + AABL', drop60_pl: '80/20 · drop 60% + PL',
    }[wave[3]];
    return [model, 'WaveTrack', detail, wave[4] && `${wave[4]} epochs`].filter(Boolean).join(' · ');
  }
  const match = /^(?:(bevnet|mvdet|mvdetr)_)?(wavetrack|wildtrack|multiviewx)_lite(?:_(split80|drop60|drop60_aabl_pl))?\.pt$/.exec(name);
  // The BEVNet checkpoints without an architecture prefix (wavetrack_lite.pt) keep their file name, as before.
  if (!match || !match[1]) return name;
  const [, arch, dataset, variant] = match;
  const model = {bevnet: 'BEVNet', mvdet: 'MVDet', mvdetr: 'MVDeTr'}[arch || 'bevnet'];
  const data = {wavetrack: 'WaveTrack', wildtrack: 'Wildtrack', multiviewx: 'MultiviewX'}[dataset];
  const detail = {
    split80: '80/20',
    drop60: '80/20 · drop 60%',
    drop60_aabl_pl: '80/20 · drop 60% + AABL/PL',
  }[variant] || (dataset === 'wavetrack'
    ? (arch === 'mvdet' || arch === 'mvdetr' ? 'all frames' : !arch ? 'S4 test' : '') : '');
  return [model, data, detail].filter(Boolean).join(' · ');
}

async function syncScene() {
  if (sceneRevision === state.scene_revision) return;
  const value = await api('scene');
  if (value.scene_revision !== state.scene_revision || value.scene_revision === sceneRevision) return;
  sceneRevision = value.scene_revision;
  scene = value.cameras.length ? value : null;
  focusedCamera = null;
  selectedPerson = -1;
  displayedPrediction = null;
  document.querySelector('.workspace').classList.remove('focused');
  cards.clear();
  $('cameras').replaceChildren();
  $('bev').getContext('2d').clearRect(0, 0, $('bev').width, $('bev').height);
  document.querySelector('.workspace').dataset.dataset = state.dataset || '';
  modelFormats = value.model_formats || {};
  if (state.dataset) $('model').replaceChildren(...value.checkpoints.map(name => new Option(checkpointLabel(name), name)));
  else $('model').replaceChildren();
  showCheckpoint(state.checkpoint || value.default_checkpoint || '');
  mapKey = mapImage = renderedGeneration = undefined;
  renderedKey = '';
  lastPeople = [];
  showScenarioDraft('');
  if (scene) {
    roiPaths = makeRoiPaths(scene);
    const wallsAndPillars = scene.site.objects.filter(object =>
      object.kind === 'pillar' || (object.kind === 'wall' && object.role !== 'door'));
    bboxOccluders = obstacles({objects: wallsAndPillars});
    makeCards();
  }
  updateControls();
}

const compactMap = matchMedia('(max-width: 650px) and (orientation: portrait)');
let mapKey, mapImage;
let roiPaths;
let bboxOccluders;

function makeRoiPaths(scene) {
  const spacing = state.dataset === 'wavetrack' ? undefined : .04;
  return cameraRoiSegments(scene, spacing).map(({border, grid}, i) => {
    const [width, height] = scene.cameras[i].size;
    const sx = 640 / width, sy = 360 / height;
    const pathFor = edges => {
      const path = new Path2D();
      for (const edge of edges) {
        for (const [[x0, y0], [x1, y1]] of edge) {
          path.moveTo(x0 * sx, y0 * sy);
          path.lineTo(x1 * sx, y1 * sy);
        }
      }
      return path;
    };
    return {border: pathFor(border), grid: pathFor(grid)};
  });
}

function drawCameras() {
  if (!scene) return;
  const showOccluded = $('show-occluded-bbox').checked;
  for (const cam of scene.cameras) {
    const {canvas, image} = cards.get(cam.id);
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (image) {
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    } else {
      ctx.fillStyle = '#101b2b';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#6d849d';
      ctx.textAlign = 'center';
      ctx.font = '14px Segoe UI';
      ctx.fillText('Waiting for video frames', 320, 185);
    }
    const sx = canvas.width / cam.size[0], sy = canvas.height / cam.size[1];
    const {border, grid} = roiPaths[cam.id];
    if ($('show-grid').checked) {
      ctx.strokeStyle = '#ff666680';
      ctx.lineWidth = 1;
      ctx.stroke(grid);
    }
    if ($('show-roi').checked) {
      ctx.strokeStyle = '#56dfbc';
      ctx.lineWidth = 2;
      ctx.stroke(border);
    }
    if (!$('show-bbox').checked) continue;
    ctx.lineWidth = 2;
    ctx.font = '11px Segoe UI';
    ctx.textAlign = 'left';
    const cylinderMode = $('person-shape').value === 'cylinder';
    const people = cylinderMode ? [...lastPeople].sort((a, b) =>
      Math.hypot(b.x - cam.center[0], b.y - cam.center[1]) -
      Math.hypot(a.x - cam.center[0], a.y - cam.center[1])) : lastPeople;
    for (const person of people) {
      const box = person.boxes[cam.id];
      if (!box || (!showOccluded && !bodyVisible(cam, person, box, bboxOccluders))) continue;
      const [left, top, right, bottom] = box;
      const x = left * sx, y = top * sy;
      const color = lastPeople[selectedPerson] === person ? '#00ff00' : person.inside ? '#ffbf69' : '#aabbd0';
      ctx.strokeStyle = color;
      if (cylinderMode) drawCylinder(ctx, cam, person, color, sx, sy);
      else ctx.strokeRect(x, y, (right - left) * sx, (bottom - top) * sy);
      const labelY = Math.max(14, y);
      ctx.fillStyle = '#0a101bda';
      ctx.fillRect(x, labelY - 15, 48, 15);
      ctx.fillStyle = lastPeople[selectedPerson] === person ? '#00ff00' : '#ffdbab';
      ctx.fillText(Math.round(person.score * 100) + '%', x + 4, labelY - 4);
    }
  }
}

function drawBev(people = lastPeople) {
  if (!scene) return;
  const selected = state?.selected ?? scene.cameras.map(cam => cam.id);
  const cameraMask = selected.reduce((mask, id) => mask + 2 ** id, 0);
  if (!cameraMask) return;
  const key = [+$('show-roi').checked, +!compactMap.matches, cameraMask].join('/') + '?scene=' + sceneRevision;
  if (key !== mapKey) {
    mapKey = key;
    const image = new Image();
    image.onload = () => {
      if (mapKey !== key) return;
      mapImage = image;
      drawBev();
    };
    image.src = '/api/site-map/' + key;
  }
  if (!mapImage) return;

  const canvas = $('bev'), ctx = canvas.getContext('2d');
  const {extent, padding, scale} = scene.map;
  const [xMin, , , yMax] = scene.site.bounds;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(mapImage, 0, 0);
  ctx.save();
  ctx.beginPath();
  ctx.rect(padding, padding, extent, extent);
  ctx.clip();
  for (const person of people) {
    const x = Math.round(padding + (person.x - xMin) * scale);
    const y = Math.round(padding + (yMax - person.y) * scale);
    ctx.beginPath();
    ctx.arc(x, y, 6.5, 0, 2 * Math.PI);
    const highlighted = lastPeople[selectedPerson] === person;
    ctx.fillStyle = highlighted ? '#00ff00' : person.inside ? '#ed9744' : '#9bafc6';
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#eff3f4';
    ctx.stroke();
    if (highlighted) {
      ctx.beginPath();
      ctx.arc(x, y, 11, 0, 2 * Math.PI);
      ctx.strokeStyle = '#00ff00';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }
  ctx.restore();
}
compactMap.addEventListener('change', () => drawBev());
$('bev').addEventListener('click', event => {
  if (state?.phase !== 'paused' || !lastPeople.length ||
      displayedPrediction !== predictionKey(state) || rendering) return;
  const canvas = event.currentTarget;
  const bounds = canvas.getBoundingClientRect();
  const x = (event.clientX - bounds.left) * canvas.width / bounds.width;
  const y = (event.clientY - bounds.top) * canvas.height / bounds.height;
  const {padding, scale} = scene.map;
  const [xMin, , , yMax] = scene.site.bounds;
  let nearest = -1, distance = 11;
  lastPeople.forEach((person, index) => {
    const personX = padding + (person.x - xMin) * scale;
    const personY = padding + (yMax - person.y) * scale;
    const candidate = Math.hypot(x - personX, y - personY);
    if (candidate <= distance) { nearest = index; distance = candidate; }
  });
  if (nearest < 0) return;
  selectedPerson = nearest;
  drawCameras();
  drawBev();
});
function updateCameraButtons() {
  const canChange = state.phase === 'paused' && state.source_ready && state.camera_toggles && !cameraPending;
  for (const [id, {div, button}] of cards) {
    const active = state.selected.includes(id);
    const lastActive = active && state.selected.length === 1;
    button.disabled = !canChange || lastActive;
    button.textContent = active ? 'Off' : 'On';
    button.setAttribute('aria-label', (active ? 'Turn off ' : 'Turn on ') + div.dataset.name);
    button.title = !state.camera_toggles ? 'This checkpoint uses all cameras'
      : lastActive ? 'Keep at least one camera on' : button.getAttribute('aria-label');
    div.classList.toggle('off', !active);
  }
}

function updateBenchmark() {
  const rows = state.benchmark;
  const backendLabel = [...$('inference-backend').options]
    .find(option => option.value === rows[0]?.backend)?.label;
  $('benchmark-summary').textContent = rows.length
    ? 'Selected batch size ' + state.batch + ' · ' + sourceNames[rows[0].source] +
      ' · Prefetch ' + (rows[0].prefetch ? 'on' : 'off') + (backendLabel ? ' · ' + backendLabel : '')
    : 'No results yet';
  $('benchmark-rows').replaceChildren();
  for (const row of rows) {
    const tr = $('benchmark-rows').insertRow();
    if (row.batch === state.batch) tr.className = 'chosen';
    const values = row.error
      ? [row.batch, row.error, '—', '—', '—', '—']
      : [row.batch, fixed(row.fps), fixed(row.median_ms) + ' ms', fixed(row.p95_ms) + ' ms',
         fixed(row.input_span_ms) + ' ms', row.cameras];
    for (const value of values) tr.insertCell().textContent = value;
  }
}

const sourceNames = {cache:'FP16 cache', mp4:'Direct MP4', images:'Direct images'};
let cacheSourceKey;
function syncFolderInput(id, previous, value) {
  if (previous !== value) $(id).value = value || '';
  return value;
}

function updateCacheControls(idle) {
  const {dataset, cache_directory, cache_media: media, cache_fps, cache_progress: progress, cache_build} = state;
  $('cache-form').hidden = !media;
  if (!media) {
    cacheSourceKey = undefined;
    return;
  }
  $('cache-fields').disabled = !idle || cachePending;
  shownCacheDirectory = syncFolderInput('cache-directory', shownCacheDirectory, cache_directory);
  const key = [dataset, media.kind, media.fps].join('/');
  if (key !== cacheSourceKey) {
    $('cache-fps').max = media.fps;
    $('cache-fps').value = Math.min(15, media.fps);
    cacheSourceKey = key;
  }
  const fps = $('cache-fps').valueAsNumber;
  const valid = Number.isFinite(fps) && 0 < fps && fps <= media.fps;
  $('cache-generate').disabled = !(state.phase === 'paused' && state.source_ready && valid);
  const sets = Math.ceil(media.total / media.fps * fps);
  const input = state.input_size;
  let size = '';
  if (valid && input) {
    const megabytes = sets * input[0] * input[1] * media.cameras * 6 / 1e6;
    const volume = megabytes < 1000 ? fixed(megabytes) + ' MB' : fixed(megabytes / 1000, 2) + ' GB';
    size = ' · ' + volume + ' + JPEGs';
  }
  $('cache-estimate').textContent = 'Full dataset · ' + sourceNames[media.kind] + ' · Max ' + media.fps + ' FPS' + size;
  $('cache-ready').textContent = cache_fps ? 'Cache available at ' + cache_fps + ' FPS' : '';
  const building = state.phase === 'caching';
  $('cache-job').hidden = !building;
  $('cache-cancel').disabled = cache_build === 'cancelling';
  $('cache-progress').value = progress.total ? 100 * progress.completed / progress.total : 0;
  $('cache-job-label').textContent = (cache_build === 'cancelling' ? 'Cancelling · ' : 'Generating · ') +
    progress.completed + ' / ' + progress.total + ' frame sets' +
    (progress.fps > 0 ? ' · ' + fixed(progress.fps) + ' sets/s' : '');
}

function updateDatasetControls(idle, phase) {
  const {datasets, dataset, dataset_root, dataset_errors, needs_dataset_folder, legacy} = state;
  const active = datasets.find(item => item.id === dataset);
  const picker = $('dataset-select');
  const key = JSON.stringify(datasets);
  if (key !== datasetListKey) {
    picker.replaceChildren(...datasets.map(({id, name}) => new Option(name, id)));
    datasetListKey = key;
  }
  picker.value = dataset || '';
  picker.disabled = !datasets.length || datasetPending || !(idle || phase === 'running');
  $('dataset-menu').hidden = legacy || !dataset_root;
  $('dataset-label').textContent = active?.name || 'Dataset';
  $('dataset-form').hidden = legacy;
  $('dataset-fields').disabled = datasetPending || !(idle || phase === 'running');
  shownDatasetRoot = syncFolderInput('dataset-root', shownDatasetRoot, dataset_root);
  $('dataset-scan-report').textContent = Object.entries(dataset_errors)
    .map(([name, message]) => name + ' — ' + message).join('\n');
  if (needs_dataset_folder && !$('dataset-setup').open) $('dataset-setup').showModal();
  if (!needs_dataset_folder && $('dataset-setup').open) $('dataset-setup').close();

  updateCacheControls(idle);

  const sourceKey = state.sources.join(',');
  if (sourceKey !== sourceListKey) {
    $('source').replaceChildren(...state.sources.map(source => new Option(sourceNames[source], source)));
    sourceListKey = sourceKey;
  }
}

function updateControls() {
  const {phase, source_ready: ready, metrics} = state;
  const paused = phase === 'paused';
  const idle = ['idle', 'paused', 'error'].includes(phase);
  updateDatasetControls(idle, phase);
  $('message').textContent = controlError || state.message;
  $('model').disabled = !idle || !state.dataset || !$('model').options.length;
  $('model-format').disabled = $('model').disabled;
  $('load').disabled = $('model').disabled;
  if (state.checkpoint && state.checkpoint !== shownCheckpoint) {
    showCheckpoint(state.checkpoint);
    shownCheckpoint = state.checkpoint;
  }
  updateModelPending();
  $('model-fallback').hidden = !state.using_wave_weights;
  if (state.using_wave_weights) $('model-fallback').textContent = 'Using WaveTrack weights for this dataset';
  const backend = $('inference-backend');
  const backendNote = $('inference-backend-note');
  const pendingBackend = state.inference_backend_pending;
  backend.disabled = !idle || !state.device || backendPending;
  if (!backendPending) backend.value = pendingBackend || state.inference_backend;
  for (const option of backend.options) {
    const unavailable = state.inference_backends[option.value];
    option.disabled = Boolean(unavailable);
    option.title = unavailable || '';
  }
  // Which file the running model was read from, then why an option is unavailable.
  const onnx = state.model_file?.endsWith('.onnx');
  const notes = [state.model_file && (onnx ? `Running ${state.model_file}: the whole model on TensorRT FP16.`
                                           : `Running ${state.model_file}.`),
                 ...Object.values(state.inference_backends || {})].filter(Boolean);
  backendNote.hidden = !notes.length;
  backendNote.textContent = [...new Set(notes)].join(' ');
  $('inference-backend-progress').hidden = !pendingBackend;
  if (pendingBackend) {
    const label = backend.selectedOptions[0]?.label || 'Inference backend';
    const elapsed = state.inference_backend_elapsed;
    const help = pendingBackend === 'tensorrt' ? ' A new engine can take a few minutes to build.' : '';
    $('inference-backend-status').textContent = `Preparing ${label} · ${elapsed}s.${help}`;
  }
  $('source').disabled = !idle || !state.dataset || mp4OptionsPending;
  $('source').value = state.source;
  updateMp4Options();
  $('benchmark').disabled = !paused || !ready || mp4OptionsPending || backendPending;
  const toggle = $('toggle');
  const running = phase === 'running';
  const playbackAction = running ? 'Pause inference' : 'Resume inference';
  toggle.disabled = !(running || (paused && ready)) || mp4OptionsPending || backendPending;
  toggle.classList.toggle('playing', running);
  toggle.setAttribute('aria-label', playbackAction);
  toggle.title = playbackAction;
  const timeline = $('timeline');
  timeline.disabled = !paused || !ready;
  timeline.min = state.timeline_start;
  timeline.max = Math.max(state.timeline_start, state.timeline_end - 1);
  if (document.activeElement !== timeline) {
    const frame = state.mode === 'realtime' ? Math.floor(state.playhead_s * state.source_fps) : state.next_frame;
    timeline.value = Math.max(Number(timeline.min), Math.min(Number(timeline.max), frame));
  }
  paintTimeline();
  $('batch').disabled = !paused || !ready || state.mode === 'realtime';
  $('playback-mode').disabled = !paused || !ready;
  $('playback-mode').value = state.mode;
  $('batch').value = state.batch;
  updateCameraButtons();

  $('duration').textContent = '/ ' + formatTime(state.timeline_end_s);
  $('fps').textContent = fixed(metrics.delivered_fps);
  $('gpu').textContent = fixed(metrics.infer_ms) + ' ms';
  $('cache-meta').textContent = ready
    ? state.input_size.join(' × ') + ' · ' + state.total_frames + ' frame sets · ' + state.source_fps + ' FPS · ' +
      (state.source === 'cache' ? fixed(state.cache_size_gb, 2) + ' GB cache' : sourceNames[state.source])
    : '';
  updateScenarios();
  if ($('benchmark-panel').open) updateBenchmark();
}

async function render() {
  if (rendering || !scene || sceneRevision !== state?.scene_revision) return;
  const {latest, selected, generation} = state;
  if (generation !== renderedGeneration) {
    renderedGeneration = generation;
    selectedPerson = -1;
    displayedPrediction = null;
    lastPeople = [];
    for (const card of cards.values()) card.image = null;
    drawCameras();
    drawBev();
    $('position').textContent = '';
  }
  if (!state.source_ready) return;
  const frame = latest?.frame ?? Math.min(state.next_frame, state.timeline_end - 1);
  const key = [generation, frame, selected.join(','), !!latest].join(':');
  if (key === renderedKey) return;
  rendering = true;
  try {
    const loaded = await Promise.all(selected.map(async id => {
      const image = new Image();
      image.src = '/api/frame/' + generation + '/' + frame + '/' + id;
      await image.decode();
      return [id, image];
    }));
    if (state.generation !== generation) return;
    for (const [id, image] of loaded) cards.get(id).image = image;
    selectedPerson = -1;
    displayedPrediction = latest ? predictionKey({scene_revision: sceneRevision, generation, latest}) : null;
    lastPeople = latest?.people || [];
    renderedKey = key;
    drawCameras();
    drawBev();
    if (state.mode !== 'realtime') $('time').textContent = formatTime(frame / state.source_fps);
    $('position').textContent = latest
      ? (frame + 1) + ' / ' + state.total_frames + ' frame sets · Prediction at ' + formatTime(latest.time_s)
      : 'No predictions yet';
  } catch (error) {
    if (state.generation === generation) console.warn('Frame display:', error.message);
  } finally {
    rendering = false;
  }
}

let shownCheckpoint, modelFormats = {};
const stemOf = name => name.replace(/\.(pt|onnx)$/, '');
// Model file: <name>.pt runs the original pipeline (PyTorch, channels-last or TensorRT FP16 backbone);
// <name>.onnx is the separate option that runs the whole exported model as one TensorRT FP16 engine.
function chosenCheckpoint() {
  const entry = $('model').value;
  return entry ? `${stemOf(entry)}.${$('model-format').value}` : '';
}
function updateFormatOptions() {
  const formats = modelFormats[$('model').value] || ['pt'];
  for (const option of $('model-format').options) {
    option.disabled = !formats.includes(option.value);
    option.title = option.disabled ? `No ${stemOf($('model').value)}.${option.value} in checkpoints/` : '';
  }
  if (!formats.includes($('model-format').value)) $('model-format').value = formats[0];
  const note = $('model-format-note');
  note.hidden = formats.length > 1;
  note.textContent = formats.includes('onnx') ? 'Only the .onnx file exists for this model.'
    : `No .onnx file. Export it with: python -m realtime_demo.export_onnx ${stemOf($('model').value)}.pt`;
}
function showCheckpoint(name) {
  const entry = [...$('model').options].find(option => stemOf(option.value) === stemOf(name));
  if (!entry) return;
  $('model').value = entry.value;
  $('model-format').value = name.endsWith('.onnx') ? 'onnx' : 'pt';
  updateFormatOptions();
}
// Choosing a checkpoint does nothing until Load model is clicked (unlike Inference backend, which applies at once).
// Say so whenever the menu and the running model disagree, so a demo never runs the wrong model unnoticed.
function updateModelPending() {
  const chosen = chosenCheckpoint();
  const pending = Boolean(state?.checkpoint && chosen && chosen !== state.checkpoint && state.phase !== 'loading');
  $('model-pending').hidden = !pending;
  if (pending) $('model-pending').textContent =
    `Not loaded yet. Running: ${checkpointLabel(state.checkpoint)} (${state.checkpoint.split('.').pop()}). Click Load model.`;
  $('load').classList.toggle('needed', pending);
}
$('model').onchange = () => { updateFormatOptions(); updateModelPending(); };
$('model-format').onchange = updateModelPending;
$('load').onclick = () => action('load', {checkpoint: chosenCheckpoint()});
$('inference-backend').onchange = async event => {
  const backend = event.target.value;
  backendPending = true;
  updateControls();
  try {
    await action('inference-backend', {backend});
  } finally {
    backendPending = false;
    updateControls();
  }
};
$('source').onchange = () => action('source', {source: $('source').value});
$('dataset-settings').onclick = event => {
  event.stopPropagation();
  openMenu($('settings-menu'));
  $('dataset-root').focus();
};
$('dataset-select').onchange = async () => {
  datasetPending = true;
  try {
    const dataset = $('dataset-select').value;
    updateControls();
    await action('datasets/select', {dataset});
  } finally {
    datasetPending = false;
    updateControls();
  }
};
async function scanDataset(event, input) {
  event.preventDefault();
  datasetPending = true;
  $('dataset-setup-error').hidden = true;
  $('dataset-setup-scan').disabled = true;
  updateControls();
  try {
    if (await action('datasets/scan', {directory: $(input).value}) && !state.datasets.length) {
      openMenu($('settings-menu'));
    }
  } finally {
    datasetPending = false;
    $('dataset-setup-scan').disabled = false;
    updateControls();
  }
}
$('dataset-setup').addEventListener('cancel', event => event.preventDefault());
$('dataset-setup-form').onsubmit = event => scanDataset(event, 'dataset-setup-root');
$('dataset-form').onsubmit = event => scanDataset(event, 'dataset-root');
$('cache-form').onsubmit = async event => {
  event.preventDefault();
  const generate = event.submitter === $('cache-generate');
  const directory = $('cache-directory').value;
  const fps = $('cache-fps').valueAsNumber;
  cachePending = true;
  updateControls();
  try {
    await (generate ? action('cache/generate', {directory, fps}) : action('cache-directory', {directory}));
  } finally {
    cachePending = false;
    updateControls();
  }
};
$('cache-fps').oninput = () => updateCacheControls(['idle', 'paused', 'error'].includes(state.phase));
$('cache-cancel').onclick = () => action('cache/cancel');

function updateMp4Options() {
  const editable = ['idle', 'paused'].includes(state.phase);
  $('mp4-remap-label').hidden = state.source !== 'mp4' || !state.can_fuse_remap;
  $('mp4-options').disabled = !editable || mp4OptionsPending;
  if (!mp4OptionsPending) {
    $('mp4-fused-remap').checked = state.mp4_options.fused_remap;
    $('mp4-prefetch').checked = state.mp4_options.prefetch;
  }
}

async function changeMp4Options() {
  const options = {fused_remap: $('mp4-fused-remap').checked, prefetch: $('mp4-prefetch').checked};
  mp4OptionsPending = true;
  updateControls();
  try {
    await action('mp4-options', options);
  } finally {
    mp4OptionsPending = false;
    updateControls();
  }
}

$('mp4-fused-remap').onchange = $('mp4-prefetch').onchange = changeMp4Options;
$('benchmark').onclick = () => action('benchmark');
$('toggle').onclick = () => action(state.phase === 'running' ? 'pause' : 'resume');
function paintTimeline() {
  const timeline = $('timeline');
  const span = Number(timeline.max) - Number(timeline.min);
  const percent = span > 0 ? 100 * (timeline.value - timeline.min) / span : 0;
  timeline.style.setProperty('--played', percent + '%');
}
$('timeline').addEventListener('input', () => {
  paintTimeline();
  $('time').textContent = formatTime(+$('timeline').value / state.source_fps);
});
$('timeline').addEventListener('change', () => action('config', {frame: +$('timeline').value}));
$('batch').onchange = () => action('config', {batch: +$('batch').value});
$('playback-mode').onchange = () => action('config', {mode: $('playback-mode').value});
$('show-bbox').onchange = drawCameras;
$('person-shape').onchange = drawCameras;
$('show-occluded-bbox').onchange = drawCameras;
$('show-roi').onchange = () => { drawCameras(); drawBev(); };
$('show-grid').onchange = drawCameras;

let scenarioListKey;
let scenarioPending = false;

function showScenarioDraft(id) {
  const scenario = state.scenarios.find(item => item.id === id);
  $('scenario-list').value = scenario?.id || '';
  $('scenario-name').value = scenario?.name || '';
  $('scenario-start').value = scenario?.start_s ?? '';
  $('scenario-end').value = scenario?.end_s ?? '';
  $('scenario-error').hidden = true;
  updateScenarioButtons();
}

function updateScenarioButtons() {
  const id = $('scenario-list').value;
  $('scenario-fields').disabled = state.phase !== 'paused' || !state.source_ready || scenarioPending;
  $('scenario-save').textContent = id ? 'Save' : 'Add';
  $('scenario-delete').disabled = !id;
  $('scenario-enter').disabled = !id;
  $('scenario-exit').disabled = !state.active_scenario;
}

function updateScenarios() {
  const list = $('scenario-list');
  const key = JSON.stringify(state.scenarios);
  if (key !== scenarioListKey) {
    const id = list.value;
    list.replaceChildren(new Option('New scenario', ''));
    for (const scenario of state.scenarios) list.add(new Option(scenario.name, scenario.id));
    if (state.scenarios.some(scenario => scenario.id === id)) list.value = id;
    else if (id) showScenarioDraft('');
    scenarioListKey = key;
  }
  const active = state.active_scenario;
  $('scenario-menu').classList.toggle('active', !!active);
  $('scenario-active').textContent = active ? active.name : 'Free playback';
  $('scenario-menu').querySelector('summary').title = $('scenario-active').textContent;
  for (const id of ['scenario-start', 'scenario-end']) $(id).max = state.video_duration_s;
  updateScenarioButtons();
}

async function scenarioAction(operation, body) {
  scenarioPending = true;
  updateScenarioButtons();
  try {
    return await action('scenarios/' + operation, body);
  } finally {
    scenarioPending = false;
    updateScenarioButtons();
  }
}

$('scenario-list').onchange = () => showScenarioDraft($('scenario-list').value);
$('scenario-form').onsubmit = async event => {
  event.preventDefault();
  const id = $('scenario-list').value;
  const saved = await scenarioAction('save', {id: id || null, name: $('scenario-name').value,
    start_s: $('scenario-start').valueAsNumber, end_s: $('scenario-end').valueAsNumber});
  if (saved) showScenarioDraft(id || state.scenarios.at(-1).id);
};
$('scenario-delete').onclick = async () => {
  if (await scenarioAction('delete', {id: $('scenario-list').value})) showScenarioDraft('');
};
$('scenario-enter').onclick = () => scenarioAction('select', {id: $('scenario-list').value});
$('scenario-exit').onclick = () => scenarioAction('select', {id: null});

const menus = [...document.querySelectorAll('.menu')];
function openMenu(active) {
  for (const menu of menus) if (menu !== active) menu.open = false;
  if (active) active.open = true;
}
$('benchmark-panel').addEventListener('toggle', () => {
  if (state && $('benchmark-panel').open) updateBenchmark();
});
document.addEventListener('click', event => {
  const active = event.target.closest('.menu');
  for (const menu of menus) if (menu !== active) menu.open = false;
});
// Keys 1-6 (top row or numpad): the six pause scenes (scenarios shorter than 1 s, in file order). Instead of showing
// the single frame, leave any active scenario, seek to the scene's start and keep inferring from there.
let scenePending = false;
const pauseScenes = () => (state?.scenarios || []).filter(scene => scene.end_s - scene.start_s < 1).slice(0, 6);
async function waitForPhase(phases) {
  for (let i = 0; i < 100 && !phases.includes(state.phase); i++) {
    await new Promise(resolve => setTimeout(resolve, 100));
    acceptState(await api('state'));
  }
  updateControls();
  return phases.includes(state.phase);
}
async function playScene(scene) {
  scenePending = true;
  try {
    if (state.phase === 'running' && !await action('pause')) return;
    if (!await waitForPhase(['paused'])) return;
    if (state.active_scenario && !await action('scenarios/select', {id: null})) return;
    const frame = Math.min(state.total_frames - 1, Math.ceil(scene.start_s * state.source_fps - 1e-9));
    if (await action('config', {frame})) await action('resume');
  } finally {
    scenePending = false;
  }
}
document.addEventListener('keydown', event => {
  const sceneIndex = '123456'.indexOf(event.key);
  if (event.key.length === 1 && sceneIndex >= 0 && !event.repeat && !event.ctrlKey && !event.altKey &&
      !event.metaKey && !event.target.closest('input, select, textarea, [contenteditable="true"]') &&
      state?.device && ['paused', 'running'].includes(state.phase) && !scenePending) {
    const scene = pauseScenes()[sceneIndex];
    if (scene) {
      event.preventDefault();
      playScene(scene);
    }
    return;
  }
  if (event.key === 'Tab' && !event.ctrlKey && !event.altKey && !event.metaKey &&
      state?.phase === 'paused' && lastPeople.length && displayedPrediction === predictionKey(state) &&
      !rendering && !menus.some(menu => menu.open) && !document.querySelector('dialog[open]') &&
      !event.target.closest('input, select, textarea, button:not(#toggle), summary, a, [contenteditable="true"]')) {
    event.preventDefault();
    selectedPerson = event.shiftKey
      ? (selectedPerson <= 0 ? lastPeople.length - 1 : selectedPerson - 1)
      : (selectedPerson + 1) % lastPeople.length;
    drawCameras();
    drawBev();
    return;
  }
  if (event.key !== 'Escape') return;
  const active = menus.find(menu => menu.open);
  if (active) {
    openMenu(null);
    active.querySelector('summary').focus();
  }
});

async function poll() {
  try {
    acceptState(await api('state'));
    updateControls();
    await syncScene();
    await render();
    if (!refreshedOnOpen) {
      refreshedOnOpen = true;
      if (!state.legacy && state.dataset_root) void action('datasets/refresh');
    }
  } catch (error) {
    $('message').textContent = 'Unable to update the demo. ' + error.message;
    openMenu($('settings-menu'));
  }
  setTimeout(poll, state?.phase === 'running' ? 25 : 300);
}
poll();

function animateClock(){
  if(state?.mode==='realtime' && state.source_ready && document.activeElement!==$('timeline')){
    const duration=state.timeline_end_s;
    const elapsed=state.clock_running?(performance.now()-clockAnchorAt)/1000:0;
    const t=Math.min(duration,clockAnchor+elapsed);
    $('time').textContent=formatTime(t);
    $('timeline').value=Math.min(state.timeline_end-1,Math.floor(t*state.source_fps));
    paintTimeline();
  }
  requestAnimationFrame(animateClock);
}
requestAnimationFrame(animateClock);
