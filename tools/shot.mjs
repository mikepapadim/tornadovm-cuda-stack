// Screenshots a running demo in headless Chrome and fails on console errors or sideways scrolling.
//   node tools/shot.mjs <url> <out.png> [script to run once loaded] [expression to wait for] [settle ms]
// SHOT_THEN='...' runs a shell command once the page has loaded, for example to stop the server.
// SHOT_READY='expression' waits for it before the script runs.
// SHOT_WIDTH=390 gives a phone-width page. Needs Node 22+ and google-chrome (or CHROME=...).
import {execSync, spawn} from 'node:child_process';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

const [url, out, script = 'true', until = 'true', settle = '1500'] = process.argv.slice(2);
const width = Number(process.env.SHOT_WIDTH ?? 1600), height = Number(process.env.SHOT_HEIGHT ?? 1000);
const profile = mkdtempSync(join(tmpdir(), 'shot-'));
const chrome = spawn(process.env.CHROME ?? 'google-chrome', ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  `--window-size=${width},${height}`, '--hide-scrollbars', '--enable-unsafe-swiftshader', 'about:blank'], {stdio: 'ignore'});
const sleep = ms => new Promise(r => setTimeout(r, ms));
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => { chrome.kill(); process.exit(1); });
const pending = new Map(), errors = [];
let ws, id = 0;
const send = (method, params = {}) => new Promise(done => { pending.set(++id, done); ws.send(JSON.stringify({id, method, params})); });
const evaluate = async expression => {
  const r = (await send('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true})).result;
  if (r.exceptionDetails) errors.push(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result?.value;
};
try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    try { const port = readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]; target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page'); } catch { await sleep(200); }
  }
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  ws.onmessage = m => {
    const d = JSON.parse(m.data);
    if (pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
    if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
    if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') errors.push(d.params.args.map(a => a.value ?? a.description).join(' '));
    if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error' && !/favicon/.test(d.params.entry.url)) errors.push(d.params.entry.text + ' ' + (d.params.entry.url ?? ''));
  };
  await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: width < 700 ? 2 : 1, mobile: width < 700});
  await send('Page.navigate', {url});
  await sleep(1500);
  if (process.env.SHOT_THEN) execSync(process.env.SHOT_THEN, {stdio: 'inherit'});
  for (let i = 0; process.env.SHOT_READY && i < 100 && !await evaluate(`Boolean(${process.env.SHOT_READY})`); i++) await sleep(200);
  await evaluate(`(async () => { ${script} })()`);
  const start = Date.now();
  let met = false;
  while (!met && Date.now() - start < 90_000) { met = await evaluate(`Boolean(${until})`); if (!met) await sleep(300); }
  if (!met) errors.push(`gave up waiting for ${until}`);
  await sleep(Number(settle));
  const h = await evaluate('document.documentElement.scrollHeight'), sw = await evaluate('document.documentElement.scrollWidth');
  if (sw > width) errors.push(`the page is ${sw} px wide in a ${width} px window`);
  const shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: true, clip: {x: 0, y: 0, width, height: h, scale: 1}});
  writeFileSync(out, Buffer.from(shot.result.data, 'base64'));
  console.log(`${out}: ${width} x ${h}, ${errors.length} errors`);
  errors.forEach(e => console.log('  ' + e));
  process.exitCode = errors.length ? 1 : 0;
} finally {
  ws?.close(); chrome.kill(); await sleep(300); rmSync(profile, {recursive: true, force: true});
}
