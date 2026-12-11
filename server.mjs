import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { solve } from './trixvler.mjs';
import { solveRecaptcha } from './recaptcha.mjs';
import { solveTurnstile } from './turnstile.mjs';

process.on('uncaughtException', (e) => {
  if (e && (e.code === 'EPIPE' || e.code === 'ECONNRESET')) return;
  console.error('uncaught', e);
});

const __dir = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 8080);
const KEY = process.env.TRIXVLER_KEY || '';
const DASH = path.join(__dir, 'public', 'index.html');

class JsonLineWorker {
  constructor(script) {
    this.script = script;
    this.child = null;
    this.buffer = '';
    this.stderr = '';
    this.nextId = 1;
    this.pending = new Map();
  }

  start() {
    if (this.child) return;
    const child = spawn('python3', [this.script, '--worker'], {
      cwd: __dir,
      env: process.env,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    this.child = child;
    child.stdout.on('data', (chunk) => this.onData(chunk));
    child.stderr.on('data', (chunk) => {
      this.stderr = (this.stderr + chunk.toString()).slice(-2000);
    });
    child.on('error', (err) => this.fail(err));
    child.on('exit', (code, signal) => {
      if (this.child !== child) return;
      const detail = this.stderr.trim().split('\n').at(-1) || signal || code;
      this.fail(new Error(`vision-worker-exit: ${detail}`), false);
    });
  }

  onData(chunk) {
    this.buffer += chunk.toString();
    for (;;) {
      const end = this.buffer.indexOf('\n');
      if (end < 0) return;
      const line = this.buffer.slice(0, end).trim();
      this.buffer = this.buffer.slice(end + 1);
      if (!line) continue;
      let out;
      try {
        out = JSON.parse(line);
      } catch {
        this.fail(new Error(`bad-vision-output: ${line.slice(0, 120)}`));
        return;
      }
      const entry = this.pending.get(out._id);
      if (!entry) continue;
      this.pending.delete(out._id);
      clearTimeout(entry.timer);
      delete out._id;
      entry.resolve(out);
    }
  }

  fail(err, kill = true) {
    const child = this.child;
    this.child = null;
    this.buffer = '';
    this.stderr = '';
    if (kill && child && !child.killed) child.kill('SIGKILL');
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(err);
    }
    this.pending.clear();
  }

  request(payload, timeoutMs = 180000) {
    if (this.pending.size >= 8) return Promise.reject(new Error('vision-busy'));
    this.start();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.fail(new Error('vision-timeout')), timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.child.stdin.write(`${JSON.stringify({ ...payload, _id: id })}\n`, (err) => {
        if (err && this.pending.has(id)) this.fail(err);
      });
    });
  }
}

const satoshiWorker = new JsonLineWorker(path.join(__dir, 'satoshi_cv.py'));
const visionWorker = new JsonLineWorker(path.join(__dir, 'vision_cv.py'));

const stats = { total: 0, local: 0, ai: 0, tie: 0, rcTotal: 0, rcOk: 0, tsTotal: 0, tsOk: 0, msSum: 0 };

const readBody = (req) => new Promise((resolve, reject) => {
  const chunks = [];
  let size = 0;
  req.on('data', (c) => {
    size += c.length;
    if (size > 8 * 1024 * 1024) { reject(new Error('too-large')); req.destroy(); return; }
    chunks.push(c);
  });
  req.on('end', () => resolve(Buffer.concat(chunks)));
  req.on('error', reject);
});

const send = (res, code, obj, type = 'application/json') => {
  const b = typeof obj === 'string' ? obj : JSON.stringify(obj);
  res.writeHead(code, { 'content-type': type, 'content-length': Buffer.byteLength(b) });
  res.end(b);
};

const authorized = (req) => {
  if (!KEY) return true;
  const auth = req.headers.authorization || '';
  const token = auth.startsWith('Bearer ') ? auth.slice(7) : req.headers['x-api-key'];
  return token === KEY;
};

const server = http.createServer(async (req, res) => {
  req.socket?.on('error', () => {});
  res.on('error', () => {});
  const url = (req.url || '/').split('?')[0];

  if (req.method === 'GET' && (url === '/' || url === '/index.html')) {
    try {
      return send(res, 200, fs.readFileSync(DASH, 'utf8'), 'text/html; charset=utf-8');
    } catch {
      return send(res, 500, { error: 'dashboard-missing' });
    }
  }

  if (req.method === 'GET' && url === '/health') return send(res, 200, { ok: true });

  if (req.method === 'GET' && url === '/stats') {
   return send(res, 200, {
    total: stats.total,
    local: stats.local,
    ai: stats.ai,
    tie: stats.tie,
    avgMs: stats.total ? Math.round(stats.msSum / stats.total) : 0,
    rcTotal: stats.rcTotal,
    rcOk: stats.rcOk,
    tsTotal: stats.tsTotal,
    tsOk: stats.tsOk,
   });
  }

  if (req.method === 'POST' && url === '/turnstile') {
   if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });
   const t0 = Date.now();
   try {
    const body = await readBody(req);
    const j = JSON.parse(body.toString('utf8'));
    if (!j.pageurl || !j.sitekey) return send(res, 400, { error: 'missing-pageurl-or-sitekey' });
    const out = await solveTurnstile({
     pageurl: j.pageurl,
     sitekey: j.sitekey,
     proxy: j.proxy || process.env.TURNSTILE_PROXY || 'socks5://100.64.8.24:1095',
     action: j.action,
     cdata: j.cdata,
     timeout: j.timeout,
    });
    stats.tsTotal++;
    if (out.ok) stats.tsOk++;
    stats.msSum += Date.now() - t0;
    return send(res, 200, out);
   } catch (e) {
    stats.tsTotal++;
    return send(res, 502, { ok: false, error: e.message, ms: Date.now() - t0 });
   }
  }

  if (req.method === 'POST' && url === '/recaptcha') {
   if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });
   const t0 = Date.now();
   try {
    const body = await readBody(req);
    const j = JSON.parse(body.toString('utf8'));
    const out = await solveRecaptcha({
     sitekey: j.sitekey,
     pageurl: j.pageurl,
     maxRounds: j.maxRounds,
     maxPasses: j.maxPasses,
     models: j.models,
     provider: j.provider,
     agentrouterKey: j.agentrouterKey,
     agentrouterModel: j.agentrouterModel,
     numesKey: j.numesKey,
     numesModel: j.numesModel,
     });
    stats.rcTotal++;
    if (out.ok) stats.rcOk++;
    stats.msSum += Date.now() - t0;
    return send(res, 200, out);
   } catch (e) {
    stats.rcTotal++;
    return send(res, 502, { ok: false, error: e.message, ms: Date.now() - t0 });
   }
  }

  if (req.method === 'POST' && (url === '/vision' || url === '/solve-puzzle')) {
   if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });
   const t0 = Date.now();
   try {
     const body = await readBody(req);
     const j = JSON.parse(body.toString('utf8'));
     if (!j.image) return send(res, 400, { error: 'missing-image' });
     const input = {
       image: j.image.replace(/^data:image\/\w+;base64,/, ''),
       ref: (j.ref || '').replace(/^data:image\/\w+;base64,/, ''),
       prompt: j.prompt || '',
     };
     const timeout = Math.max(30000, Math.min(Number(j.timeout) || 180000, 300000));
     const order3 = /in order|these 3|3 shapes/i.test(input.prompt || '')
       || (!String(input.prompt || '').trim() && !!input.ref);
     // monster puzzle (/solve-puzzle only): try bansos AI (qwen) first, fall back to CV.
     if (url === '/solve-puzzle' && (process.env.MCAPTCHA_AI || '1') !== '0' &&
         (process.env.BANSOS_KEY || fs.existsSync('/tmp/mc/bansos.env') || fs.existsSync('/home/runner/bansos.env'))) {
       try {
         const { execFile } = await import('node:child_process');
         const aiOut = await new Promise((resolve, reject) => {
           const p = execFile('python3', [path.join(__dir, 'vision_ai.py')], { maxBuffer: 16 * 1024 * 1024 }, (err, stdout, stderr) => {
             if (err) return reject(new Error(stderr || err.message));
             try { resolve(JSON.parse(stdout)); } catch { reject(new Error('bad-output: ' + stdout.slice(0, 120))); }
           });
           p.stdin.write(JSON.stringify({ image: input.image, ref: input.ref, prompt: input.prompt }));
           p.stdin.end();
         });
         if (aiOut && aiOut.submit === false) {
           return send(res, 200, { ok: false, gated: true, error: 'low-confidence', detail: aiOut, ms: Date.now() - t0 });
         }
         if (aiOut && aiOut.ok && Array.isArray(aiOut.points) && aiOut.points.length >= (order3 ? 3 : 1)) {
           return send(res, 200, { ...aiOut, ms: Date.now() - t0 });
         }
       } catch (e) { /* fall through to CV */ }
     }
     if (order3) return send(res, 422, { ok: false, error: 'order3-ai-failed', ms: Date.now() - t0 });
     const out = await visionWorker.request(input, timeout);
     return send(res, 200, { ...out, ms: Date.now() - t0 });
   } catch (e) {
    return send(res, 502, { ok: false, error: e.message, ms: Date.now() - t0 });
   }
  }

  if (req.method === 'POST' && url === '/solve-cosmos') {
   if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });
   const t0 = Date.now();
   try {
     const body = await readBody(req);
     const j = JSON.parse(body.toString('utf8'));
     if (!j.image) return send(res, 400, { error: 'missing-image' });
     const { execFile } = await import('node:child_process');
     const input = JSON.stringify({ image: (j.image || '').replace(/^data:image\/\w+;base64,/, '') });
     const out = await new Promise((resolve, reject) => {
       const p = execFile('python3', [path.join(__dir, 'vision_cosmos.py')],
         { maxBuffer: 16 * 1024 * 1024, timeout: 180000 }, (err, stdout, stderr) => {
           if (err) return reject(new Error(stderr || err.message));
           try { resolve(JSON.parse(stdout)); } catch { reject(new Error('bad-output: ' + stdout.slice(0, 120))); }
         });
       p.stdin.write(input);
       p.stdin.end();
     });
     return send(res, 200, { ...out, ms: Date.now() - t0 });
   } catch (e) {
     return send(res, 502, { ok: false, error: e.message, ms: Date.now() - t0 });
   }
  }

  if (req.method === 'POST' && url === '/vision-ai') {
   if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });
   const t0 = Date.now();
   try {
    const body = await readBody(req);
    const j = JSON.parse(body.toString('utf8'));
    if (!j.image) return send(res, 400, { error: 'missing-image' });
    const { execFile } = await import('node:child_process');
    const input = JSON.stringify({ image: (j.image || '').replace(/^data:image\/\w+;base64,/, ''),
      ref: (j.ref || '').replace(/^data:image\/\w+;base64,/, ''), prompt: j.prompt || '' });
    const out = await new Promise((resolve, reject) => {
      const p = execFile('python3', [path.join(__dir, 'vision_ai.py')], { maxBuffer: 16 * 1024 * 1024 }, (err, stdout, stderr) => {
        if (err) return reject(new Error(stderr || err.message));
        try { resolve(JSON.parse(stdout)); } catch { reject(new Error('bad-output: ' + stdout.slice(0, 120))); }
      });
      p.stdin.write(input); p.stdin.end();
    });
    return send(res, 200, { ...out, ms: Date.now() - t0 });
   } catch (e) {
    return send(res, 502, { ok: false, error: e.message, ms: Date.now() - t0 });
   }
  }

  if (req.method === 'POST' && (url === '/solve-satoshi' || url === '/satoshi')) {
   if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });
   const t0 = Date.now();
   try {
     const body = await readBody(req);
     const j = JSON.parse(body.toString('utf8'));
     if (!j.image) return send(res, 400, { error: 'missing-image' });
     const strip = s => (s || '').replace(/^data:image\/\w+;base64,/, '');
     const input = {
       image: strip(j.image),
       refs: (j.refs || []).map(strip),
       order: j.order || 3,
     };
     const timeout = Math.max(30000, Math.min(Number(j.timeout) || 180000, 300000));
     const out = await satoshiWorker.request(input, timeout);
     return send(res, 200, { ...out, ms: Date.now() - t0 });
   } catch (e) {
    return send(res, 502, { ok: false, error: e.message, ms: Date.now() - t0 });
   }
  }

  if (req.method === 'POST' && url === '/solve-grid') {
   if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });
   const t0 = Date.now();
   try {
     const body = await readBody(req);
     const j = JSON.parse(body.toString('utf8'));
     const img = (j.image || '').replace(/^data:image\/\w+;base64,/, '');
     if (!img) return send(res, 400, { ok: false, error: 'missing-image' });
     const rows = Math.max(1, Math.min(Number(j.rows) || 3, 8));
     const cols = Math.max(1, Math.min(Number(j.cols) || 3, 8));
     const label = String(j.label || j.prompt || '').trim() || 'tap the matching ones';
     const { execFile } = await import('node:child_process');
     const aiOut = await new Promise((resolve, reject) => {
       const p = execFile('python3', [path.join(__dir, 'vision_ai.py')],
         { maxBuffer: 16 * 1024 * 1024 }, (err, stdout, stderr) => {
           if (err) return reject(new Error((stderr || err.message || '').slice(0, 200)));
           try { resolve(JSON.parse(stdout)); } catch { reject(new Error('bad-output: ' + stdout.slice(0, 120))); }
         });
       p.stdin.write(JSON.stringify({
         image: img, ref: '', task: 'grid', rows, cols,
         prompt: 'GRIDCAP rows=' + rows + ' cols=' + cols + ' :: ' + label,
       }));
       p.stdin.end();
     });
     if (aiOut && aiOut.ok && Array.isArray(aiOut.cells)) {
       return send(res, 200, { ok: true, task: 'grid', cells: aiOut.cells,
         rows: aiOut.rows || rows, cols: aiOut.cols || cols,
         votes: aiOut.votes || {}, ms: Date.now() - t0 });
     }
     return send(res, 200, { ok: false, task: 'grid', cells: [],
       error: (aiOut && aiOut.error) || 'no-consensus',
       votes: (aiOut && aiOut.votes) || {}, ms: Date.now() - t0 });
   } catch (e) {
     return send(res, 502, { ok: false, error: e.message, ms: Date.now() - t0 });
   }
  }

  if (req.method !== 'POST' || url !== '/solve') return send(res, 404, { error: 'not-found' });

  if (!authorized(req)) return send(res, 401, { error: 'unauthorized' });

  const t0 = Date.now();
  try {
    const body = await readBody(req);
    const j = JSON.parse(body.toString('utf8'));
    const img = (j.image || '').replace(/^data:image\/\w+;base64,/, '');
    if (!img) return send(res, 400, { error: 'missing-image' });
    const buf = Buffer.from(img, 'base64');
    const out = await solve(buf, {
      apiKey: process.env.APINEX_KEY,
      model: process.env.APINEX_MODEL,
      agentrouterKey: process.env.AGENTROUTER_KEY,
      agentrouterModel: process.env.AGENTROUTER_MODEL,
      numesKey: process.env.NUMES_KEY,
      numesModel: process.env.NUMES_MODEL,
      n: j.n,
      threshold: j.threshold,
      mode: j.mode || 'auto',
    });
    stats.total++;
    stats[out.source] = (stats[out.source] || 0) + 1;
    if (out.tie) stats.tie++;
    stats.msSum += Date.now() - t0;
    return send(res, 200, out);
  } catch (e) {
    return send(res, 400, { error: e.message });
  }
});

server.listen(PORT, () => console.log(`trixvler listening :${PORT}`));
