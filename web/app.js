// One request, one frame on the GPU. The page draws what comes back and never invents a number.
// ?film=1 hides the controls and lets tools/record.mjs step the frames; ?jpeg=1 is for slow connections.
const $ = id => document.getElementById(id);
const options = new URLSearchParams(location.search);
const film = options.has('film'), jpeg = options.has('jpeg') || !['localhost', '127.0.0.1'].includes(location.hostname);
const picture = $('picture').getContext('2d', {alpha: false}), overlay = $('overlay').getContext('2d');
const about = await (await fetch('/about')).json();
const W = about.width, H = about.height;
const colours = {java: 'var(--java)', tile: 'var(--tile)', library: 'var(--library)', runtime: 'var(--runtime)'};
const groups = {'Java kernels': 'java', 'CUDA Tile': 'tile', 'Library tasks': 'library', 'CUDA runtime': 'runtime'};

// Every box: engine, what it does, colour, and the tasks whose GPU times it adds up.
const inkBoxes = [
  ['KernelContext', 'forces, flow', 'java', ['push', 'ink1', 'ink2', 'shrink']],
  ['cuFFT', 'to waves and back', 'library', ['fft', 'ifft']],
  ['CUDA Tile', 'no compression', 'tile', ['project']],
  ['cuSolverDx', 'motion arrows', 'tile', ['motion']],
  ['cuBLAS', 'energy', 'library', ['energy']],
  ['cuDNN', 'glow', 'library', ['glow']],
  ['CUDA Tile', 'colour', 'tile', ['grade']],
];
const mapOnce = [
  ['cuBLASLt', 'covariance', 'library', ['covariance']],
  ['cuSolverDx', 'factorise', 'tile', ['factor']],
  ['cuBLASDx', 'orthogonalise', 'tile', ['orthogonalise']],
  ['CUTLASS', 'project', 'library', ['embed']],
  ['cuVS', 'neighbours', 'library', ['neighbours']],
  ['cuDF', 'merge, sort', 'library', ['merge', 'order']],
  ['CUDA Tile', 'attention', 'tile', ['vote']],
];
const mapFrame = [
  ['cuSPARSE', 'pull', 'library', ['gather']],
  ['KernelContext', 'push, all pairs', 'java', ['push', 'pull', 'move', 'shine', 'darken', 'expose', 'shrink']],
  ['cuDNN', 'glow', 'library', ['glow']],
];

let words = options.get('words'), scene = '', busy = false, graph = false, arrows = false, restart = false, plain = 0, names = [], picked = null, last = null;
const mouse = {x: 0, y: 0, dx: 0, dy: 0};

const time = us => us >= 1000 ? `${(us / 1000).toFixed(us >= 9995 ? 0 : 1)} ms` : `${Math.round(us)} µs`;

function boxes(list) {
  $('pipeline').innerHTML = list.map(([engine, what, kind]) => `<li style="--c:${colours[kind]}"><b>${engine}</b><span>${what}</span><i></i></li>`).join('');
}
const shown = new Map();
function times(list, stages, offset = 0) {
  list.forEach(([, , , tasks], i) => {
    const us = tasks.reduce((sum, t) => sum + (stages[t] ?? 0), 0), key = scene + (i + offset);
    const mean = shown.has(key) ? shown.get(key) * 0.95 + us * 0.05 : us;
    shown.set(key, mean);
    $('pipeline').children[i + offset].lastChild.textContent = us ? time(mean) : '';
  });
}

async function frame(path, parameters) {
  const q = new URLSearchParams(parameters);
  if (jpeg) q.set('as', 'jpeg');
  const response = await fetch(`${path}?${q}`);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  const data = await response.arrayBuffer(), n = new DataView(data).getUint32(0, true), at = Math.floor((n + 7) / 4) * 4;
  const state = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, n)));
  if (jpeg) picture.drawImage(await createImageBitmap(new Blob([new Uint8Array(data, at)], {type: 'image/jpeg'})), 0, 0);
  else picture.putImageData(new ImageData(new Uint8ClampedArray(data, at), W, H), 0, 0);
  return state;
}

// ---------------------------------------------------------------------------------------------- scene 1

async function drawInk() {
  const q = {x: mouse.x.toFixed(1), y: mouse.y.toFixed(1), dx: mouse.dx.toFixed(2), dy: mouse.dy.toFixed(2), graph: graph ? 1 : 0};
  if (words !== null) { q.words = words; words = null; restart = false; }
  if (restart) { q.restart = 1; restart = false; }
  if (arrows) q.arrows = 1;
  mouse.dx *= 0.6; mouse.dy *= 0.6;
  const s = await frame('/ink', q);
  if (scene !== 'ink') return;
  last = s;
  overlay.clearRect(0, 0, W, H);
  if (arrows) drawArrows(s.arrows);
  if (!s.graph) plain = s.ms;
  $('big').textContent = s.ms ? `${s.ms.toFixed(1)} ms` : '';
  if (tape) film1();
  $('small').textContent = s.graph ? `per frame, one CUDA graph` : 'per frame, 16 GPU tasks';
  times(inkBoxes, s.stages);
}

function drawArrows(a) {
  overlay.lineWidth = 2.5; overlay.strokeStyle = '#fffc'; overlay.beginPath();
  for (let i = 0; i < a.length; i += 4) {
    const [x, y, u, v] = [a[i], a[i + 1], a[i + 2] * 5, a[i + 3] * 5], l = Math.hypot(u, v);
    if (l < 3 || l > 90) continue;
    const ex = x + u, ey = y + v, h = Math.min(9, l * 0.45) / l;
    overlay.moveTo(x, y); overlay.lineTo(ex, ey);
    overlay.moveTo(ex - (u + v * 0.6) * h, ey - (v - u * 0.6) * h); overlay.lineTo(ex, ey);
    overlay.lineTo(ex - (u - v * 0.6) * h, ey - (v + u * 0.6) * h);
  }
  overlay.stroke();
}

// Saves eight seconds of the scene as a video, made in the browser, to share.
let tape = null;
function film1() {
  const {canvas, pen} = tape;
  pen.drawImage($('picture'), 64, 0, 1920, 1024, 0, 0, 1920, 1024);
  pen.drawImage($('overlay'), 64, 0, 1920, 1024, 0, 0, 1920, 1024);
  pen.fillStyle = '#000'; pen.fillRect(0, 1004, canvas.width, 76);
  pen.font = '750 34px Archivo'; pen.fillStyle = '#f4f1ea'; pen.fillText('Painted by Java on CUDA', 40, 1052);
  pen.textAlign = 'right'; pen.font = '450 28px Archivo'; pen.fillStyle = '#b9b5ab'; pen.fillText('github.com/mikepapadim/tornadovm-cuda-stack', 1880, 1052); pen.textAlign = 'left';
}
function saveClip(button) {
  if (tape) return;
  const canvas = Object.assign(document.createElement('canvas'), {width: 1920, height: 1080});
  const type = ['video/mp4;codecs=avc1.640028', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t));
  tape = {canvas, pen: canvas.getContext('2d', {alpha: false})};
  film1();
  const recorder = new MediaRecorder(canvas.captureStream(30), {mimeType: type, videoBitsPerSecond: 16e6}), parts = [];
  recorder.ondataavailable = e => parts.push(e.data);
  recorder.onstop = () => {
    tape = null; button.textContent = 'Save clip (S)';
    const a = Object.assign(document.createElement('a'), {href: URL.createObjectURL(new Blob(parts, {type})), download: `java-cuda.${type.includes('mp4') ? 'mp4' : 'webm'}`});
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    document.body.dataset.clip = `${type} ${parts.reduce((n, p) => n + p.size, 0)}`;
  };
  restart = true; button.textContent = 'Saving 8 seconds'; recorder.start();
  setTimeout(() => recorder.stop(), 8000);
}

// ---------------------------------------------------------------------------------------------- scene 2

async function drawGalaxy() {
  const s = await frame('/galaxy', restart ? {restart: 1} : {});
  restart = false;
  if (scene !== 'galaxy') return;
  last = s;
  overlay.clearRect(0, 0, W, H);
  names = s.names.map(([x, y], c) => names[c] && s.step > 2 ? [names[c][0] * 0.9 + x * 0.1, names[c][1] * 0.9 + y * 0.1] : [x, y]);
  const settled = Math.min(1, Math.max(0, (s.step - 260) / 120));
  if (settled) {
    overlay.font = '750 38px Archivo'; overlay.textAlign = 'center'; overlay.lineWidth = 9; overlay.lineJoin = 'round'; overlay.globalAlpha = settled;
    const taken = [];
    names.forEach(([x, y], c) => {
      while (taken.some(([a, b]) => Math.abs(a - x) < 190 && Math.abs(b - y) < 44)) y += 12;
      taken.push([x, y]);
      overlay.strokeStyle = '#000c'; overlay.strokeText(about.classes[c].name, x, y);
      overlay.fillStyle = '#fff'; overlay.fillText(about.classes[c].name, x, y);
    });
    overlay.globalAlpha = 1;
  }
  if (picked) drawPicked();
  $('big').textContent = `step ${s.step}`;
  $('small').textContent = `${s.ms ? `${s.ms.toFixed(0)} ms per frame, ` : ''}KL ${s.loss.toFixed(2)}`;
  times(mapFrame, s.stages, mapOnce.length);
}

function drawPicked() {
  const [x, y] = picked.at;
  overlay.strokeStyle = '#fff'; overlay.lineWidth = 3;
  picked.near.forEach(n => { overlay.globalAlpha = 0.6; overlay.beginPath(); overlay.moveTo(x, y); overlay.lineTo(...n.at); overlay.stroke(); overlay.globalAlpha = 1; overlay.beginPath(); overlay.arc(...n.at, 8, 0, 7); overlay.stroke(); });
  overlay.beginPath(); overlay.arc(x, y, 18, 0, 7); overlay.stroke();
}

async function pick(query) {
  picked = await (await fetch(`/similar?${new URLSearchParams(query)}`)).json();
  const name = about.classes[picked.class].name;
  $('found').innerHTML = `<img src="/image?id=${picked.id}" alt="${name}"><h2>${name}</h2><p>${picked.predicted < 0 ? '8 most similar, by cuVS' : `Attention says: ${about.classes[picked.predicted].name}`}</p><div>${picked.near.map(n => `<img src="/image?id=${n.id}" alt="${about.classes[n.class].name}">`).join('')}</div>`;
  $('found').hidden = false;
}

// ---------------------------------------------------------------------------------------------- scene 3

const escape = s => s.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const results = new Map();
$('cells').innerHTML = about.cells.map(c => `<button class="cell" id="cell-${c.id}" style="--c:${colours[groups[c.group]]}"><b>${c.name}</b><span>${c.what}</span><i></i></button>`).join('');
for (const c of about.cells) $(`cell-${c.id}`).onclick = () => openCode(c);

async function runCells() {
  let good = 0;
  results.clear();
  document.querySelectorAll('.cell').forEach(e => { e.classList.remove('run', 'pass', 'fail'); e.lastChild.textContent = ''; });
  $('big').textContent = `0 / ${about.cells.length}`;
  for (const c of about.cells) {
    if (scene !== 'map') return;
    const e = $(`cell-${c.id}`);
    if (film) await window.stage.turn();
    e.classList.add('run');
    const r = await (await fetch(`/cell?id=${c.id}`)).json();
    results.set(c.id, r);
    e.classList.remove('run');
    e.classList.add({PASS: 'pass', FAIL: 'fail'}[r.status] ?? 'missing');
    e.lastChild.innerHTML = r.status === 'PASS' ? `<span>${escape(r.detail.replace(/(\d) us\b/g, '$1 µs'))}</span><em>${time(r.micros)}</em>` : r.status === 'FAIL' ? 'wrong result' : 'not installed';
    if (r.status === 'PASS') good++;
    $('big').textContent = `${good} / ${about.cells.length}`;
  }
  document.body.dataset.cells = 'done';
}

function openCode(c) {
  const r = results.get(c.id);
  if (!r) return;
  const box = $('code');
  box.style.setProperty('--c', colours[groups[c.group]]);
  box.querySelector('b').textContent = c.name;
  box.querySelector('span').textContent = r.detail.replace(/(\d) us\b/g, '$1 µs');
  box.querySelector('pre').innerHTML = escape(r.source).replace(/(\/\*\*[\s\S]*?\*\/|\/\/[^\n]*)|("[^"\n]*")|\b(static|void|int|float|long|short|byte|boolean|double|for|if|else|return|new|final|throws|try|private|public|var)\b|\b(\d[\d_.]*[fFL]?)\b/g,
    (m, comment, text, word, number) => `<i class="${comment ? 'c' : word ? 'k' : 'n'}" style="font-style:normal">${m}</i>`);
  box.hidden = false;
  box.querySelector('button').focus();
}
$('code').querySelector('button').onclick = () => $('code').hidden = true;

// ---------------------------------------------------------------------------------------------- moving between scenes

const tool = (label, action, pressed) => { const b = document.createElement('button'); b.textContent = label; if (pressed !== undefined) b.setAttribute('aria-pressed', pressed); b.onclick = () => { action(); if (pressed !== undefined) b.setAttribute('aria-pressed', b.getAttribute('aria-pressed') !== 'true'); }; $('tools').append(b); };

function show(name) {
  if (name === 'ink' && about.ink === false) name = 'map';
  if (name === 'galaxy' && !about.galaxy) return;
  scene = name;
  document.body.className = `scene-${name}${film ? ' film' : ''}`;
  document.querySelectorAll('nav [data-scene]').forEach(b => b.setAttribute('aria-pressed', b.dataset.scene === name));
  $('map').hidden = name !== 'map';
  $('picture').hidden = $('overlay').hidden = $('pipeline').hidden = name === 'map';
  $('found').hidden = true; picked = null;
  $('tools').replaceChildren();
  overlay.clearRect(0, 0, W, H);
  restart = true;
  if (name === 'ink') {
    $('title').textContent = 'Java paints with CUDA';
    $('subtitle').textContent = `A fluid of ${(W * H / 1e6).toFixed(1)} million cells, live on one ${about.device}`;
    boxes(inkBoxes);
    tool('CUDA graph (G)', () => graph = !graph, graph);
    tool('Motion arrows (A)', () => arrows = !arrows, arrows);
    tool('Restart (R)', () => restart = true);
    tool('Save clip (S)', () => saveClip([...$('tools').children].at(-2)));
    const box = Object.assign(document.createElement('input'), {placeholder: 'Your words, then Enter', maxLength: 24, ariaLabel: 'One or two words to paint'});
    box.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter' && box.value.trim()) { words = box.value; box.blur(); } };
    $('tools').append(box);
  } else if (name === 'galaxy') {
    $('title').textContent = '70,000 images find their place';
    $('subtitle').textContent = `Exact t-SNE from Java: 4.9 billion pairs a step on one ${about.device}`;
    boxes([...mapOnce, ...mapFrame]);
    times(mapOnce, about.galaxy.preparation);
    tool('Restart (R)', () => { restart = true; picked = null; $('found').hidden = true; });
  } else {
    $('title').textContent = 'The CUDA stack, from Java';
    $('subtitle').textContent = `TornadoVM 8.3.1, JDK ${about.java}, ${about.device}. A box lights up when its result is checked.`;
    $('small').textContent = 'results checked';
    $('code').hidden = true;
    delete document.body.dataset.cells;
    if (!film) runCells();
    tool('Run again (R)', runCells);
  }
}

async function draw() {
  if (busy) return;
  busy = true;
  try { if (scene === 'ink') await drawInk(); else if (scene === 'galaxy') await drawGalaxy(); } finally { busy = false; }
}

const place = e => { const r = $('overlay').getBoundingClientRect(); return [(e.clientX - r.left) / r.width * W, (e.clientY - r.top) / r.height * H]; };
$('overlay').addEventListener('pointermove', e => {
  const [x, y] = place(e);
  if (mouse.x) { mouse.dx = x - mouse.x; mouse.dy = y - mouse.y; }
  mouse.x = x; mouse.y = y;
});
$('overlay').addEventListener('click', e => { if (scene === 'galaxy') { const [x, y] = place(e); pick({x, y}); } });
let sleep;
addEventListener('pointermove', () => { document.body.classList.add('awake'); clearTimeout(sleep); sleep = setTimeout(() => document.body.classList.remove('awake'), 2500); });
document.querySelectorAll('nav [data-scene]').forEach(b => b.onclick = () => show(b.dataset.scene));
addEventListener('keydown', e => {
  const key = e.key.toLowerCase(), i = '123'.indexOf(key);
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (i >= 0) show(['ink', 'galaxy', 'map'][i]);
  else if (key === 'escape') $('code').hidden = true;
  else [...$('tools').children].find(b => b.textContent.endsWith(`(${key.toUpperCase()})`))?.click();
});

if (about.ink === false) document.querySelector('[data-scene=ink]')?.remove();
if (!about.galaxy) document.querySelector('[data-scene=galaxy]')?.remove();
await document.fonts.load('750 38px Archivo');
const fallbackScene = about.ink === false ? 'map' : 'ink';
show(['ink', 'galaxy', 'map'].includes(options.get('scene')) ? options.get('scene') : fallbackScene);

if (film) {
  // The recorder drives: it sets the mouse, asks for one frame, takes the screenshot, and repeats.
  window.stage = {turn: async () => {}, show, draw, pick, runCells, mouse, openCode: id => openCode(about.cells.find(c => c.id === id)), set: o => { graph = o.graph ?? graph; arrows = o.arrows ?? arrows; }, state: () => last};
} else {
  const loop = async () => { try { await draw(); } catch (e) { $('small').textContent = 'The server stopped. Start ./demo.sh again.'; await new Promise(r => setTimeout(r, 1500)); } requestAnimationFrame(loop); };
  loop();
}
document.body.dataset.ready = 'yes';
