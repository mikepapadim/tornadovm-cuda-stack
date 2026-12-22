// Films the real page in headless Chrome, one GPU frame per video frame, so that nothing is dropped.
//   node tools/record.mjs <film> <folder> [port]       films: ink, galaxy, map
// The film runs at a fixed 30 frames a second; the times it shows are the ones the page measured while filming.
// Fails on any console error. Needs Node 22+ and google-chrome (or CHROME=...).
import {spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

const [name, folder, port = '8080'] = process.argv.slice(2);
const width = 1920, height = 1080;
const profile = mkdtempSync(join(tmpdir(), 'film-')), errors = [], pending = new Map();
const chrome = spawn(process.env.CHROME ?? 'google-chrome', ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, `--window-size=${width},${height}`, '--hide-scrollbars', 'about:blank'], {stdio: 'ignore'});
const sleep = ms => new Promise(r => setTimeout(r, ms));
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => { chrome.kill(); process.exit(1); });
let ws, id = 0, shots = 0;
const send = (method, params = {}) => new Promise(done => { pending.set(++id, done); ws.send(JSON.stringify({id, method, params})); });
const run = async code => {
  const {result} = await send('Runtime.evaluate', {expression: `(async () => { ${code} })()`, returnByValue: true, awaitPromise: true});
  if (result?.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
  return result?.result?.value;
};
const shoot = async (copies = 1) => {
  const {result} = await send('Page.captureScreenshot', {format: 'jpeg', quality: 96, optimizeForSpeed: true});
  for (let i = 0; i < copies; i++) writeFileSync(join(folder, `${String(shots++).padStart(5, '0')}.jpg`), Buffer.from(result.data, 'base64'));
};
const open = async scene => {
  await send('Page.navigate', {url: `http://localhost:${port}/?film=1&scene=${scene}`});
  for (let i = 0; i < 100; i++) { await sleep(100); if (await run('return document.body?.dataset.ready === "yes"').catch(() => false)) return; }
  throw new Error('the page did not get ready');
};

const films = {
  // Starts when the words are complete. They dissolve while an unseen hand stirs, and form again: the end meets the start.
  async ink() {
    await open('ink');
    for (let i = 0; i < 480 + 68; i++) await run('await stage.draw()');
    for (let f = 0; f < 240; f++) {
      const a = f / 240 * 2 * Math.PI, stir = f > 25 && f < 120;
      const x = 1024 + 760 * Math.sin(a * 2), y = 512 + 300 * Math.sin(a * 3), dx = stir ? 13 * Math.cos(a * 2) : 0, dy = stir ? 8 * Math.cos(a * 3) : 0;
      await run(`for (let i = 0; i < 2; i++) { Object.assign(stage.mouse, {x: ${x}, y: ${y}, dx: ${dx}, dy: ${dy}}); await stage.draw(); }`);
      await shoot();
    }
  },
  async galaxy() {
    await open('galaxy');
    for (let f = 0; f < 240; f++) {
      const steps = f < 20 ? 1 : f < 150 ? 2 : 1;
      await run(`for (let i = 0; i < ${steps}; i++) await stage.draw()`);
      if (f === 185) await run('await stage.pick({id: 60000})');
      await shoot();
    }
  },
  async map() {
    await open('map');
    // Each test waits for the camera.
    await run('stage.turn = () => new Promise(go => stage.go = go); window.done = stage.runCells()');
    await shoot(12);
    for (let lit = 1; ; lit++) {
      await run('stage.go()');
      while (await run('return document.querySelectorAll(".cell.pass, .cell.fail, .cell.missing").length') < lit) await sleep(20);
      await sleep(380);
      await shoot(5);
      if (await run('return document.body.dataset.cells === "done"')) break;
    }
    await shoot(45);
    await run('stage.openCode("solverdx")');
    await shoot(90);
  },
};

try {
  mkdirSync(folder, {recursive: true});
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    try { const p = readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; target = (await (await fetch(`http://127.0.0.1:${p}/json/list`)).json()).find(t => t.type === 'page'); } catch { await sleep(200); }
  }
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  ws.onmessage = m => {
    const d = JSON.parse(m.data);
    if (pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
    if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
    if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') errors.push(d.params.args.map(a => a.value ?? a.description).join(' '));
  };
  await send('Runtime.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: false});
  const start = Date.now();
  await films[name]();
  console.log(`${name}: ${shots} frames in ${((Date.now() - start) / 1000).toFixed(0)} s, ${errors.length} errors`);
} catch (e) {
  errors.push(e.message);
} finally {
  errors.forEach(e => console.log('  ' + e));
  process.exitCode = errors.length ? 1 : 0;
  ws?.close(); chrome.kill(); await sleep(300); rmSync(profile, {recursive: true, force: true});
}
