// Finds the garment in a photo, entirely on the device.
// Model: U-2-Net (Apache-2.0), 8-bit "silueta" build from rembg (MIT). Runtime: ONNX Runtime Web (MIT).
import * as ort from './ort.mjs';

const S = 320, MEAN = [.485, .456, .406], STD = [.229, .224, .225];
let session = null;

async function init({ model, wasm, threads }) {
  ort.env.wasm.numThreads = threads || 1;
  ort.env.wasm.wasmBinary = wasm;
  session = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ['wasm'] });
}

// Run the network on one rectangle of the photo; returns a 320x320 mask, 0..1
async function infer(cv, x, y, w, h) {
  const c = new OffscreenCanvas(S, S), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(cv, x, y, w, h, 0, 0, S, S);
  const d = g.getImageData(0, 0, S, S).data, n = S * S, t = new Float32Array(n * 3);
  let max = 1;
  for (let i = 0; i < d.length; i++) if (i % 4 !== 3 && d[i] > max) max = d[i];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) t[k * n + i] = (d[i * 4 + k] / max - MEAN[k]) / STD[k];
  const r = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', t, [1, 3, S, S]) });
  const out = r[session.outputNames[0]].data;
  let lo = Infinity, hi = -Infinity;
  for (const v of out) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const m = new Float32Array(n), k = 1 / Math.max(hi - lo, 1e-6);
  for (let i = 0; i < n; i++) m[i] = (out[i] - lo) * k;
  return m;
}

function bounds(m, t) {
  let x0 = S, y0 = S, x1 = -1, y1 = -1;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) if (m[y * S + x] > t) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return x1 < 0 ? null : [x0 / S, y0 / S, (x1 + 1) / S, (y1 + 1) / S];
}

// Smoothly stretch a 320x320 mask over a rectangle of the full-size photo
function stretch(m, W, H, bx, by, bw, bh) {
  const out = new Float32Array(W * H);
  const X0 = Math.max(0, bx | 0), X1 = Math.min(W, Math.ceil(bx + bw)), Y1 = Math.min(H, Math.ceil(by + bh));
  for (let y = Math.max(0, by | 0); y < Y1; y++) {
    const v = Math.min(S - 1, Math.max(0, (y + .5 - by) / bh * S - .5)), j = v | 0, fy = v - j, a = j * S, b = Math.min(S - 1, j + 1) * S;
    for (let x = X0; x < X1; x++) {
      const u = Math.min(S - 1, Math.max(0, (x + .5 - bx) / bw * S - .5)), i = u | 0, fx = u - i, i2 = Math.min(S - 1, i + 1);
      out[y * W + x] = (m[a + i] * (1 - fx) + m[a + i2] * fx) * (1 - fy) + (m[b + i] * (1 - fx) + m[b + i2] * fx) * fy;
    }
  }
  return out;
}

function box(src, W, H, r) {
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    let s = 0, n = 0; const o = y * W;
    for (let x = 0; x < Math.min(r, W); x++) { s += src[o + x]; n++; }
    for (let x = 0; x < W; x++) {
      if (x + r < W) { s += src[o + x + r]; n++; }
      if (x - r - 1 >= 0) { s -= src[o + x - r - 1]; n--; }
      tmp[o + x] = s / n;
    }
  }
  const s = new Float32Array(W); let n = 0;
  for (let y = 0; y < Math.min(r, H); y++) { for (let x = 0; x < W; x++) s[x] += tmp[y * W + x]; n++; }
  for (let y = 0; y < H; y++) {
    if (y + r < H) { for (let x = 0; x < W; x++) s[x] += tmp[(y + r) * W + x]; n++; }
    if (y - r - 1 >= 0) { for (let x = 0; x < W; x++) s[x] -= tmp[(y - r - 1) * W + x]; n--; }
    for (let x = 0; x < W; x++) out[y * W + x] = s[x] / n;
  }
  return out;
}

// Guided filter: pulls the soft mask edge onto the real edge in the photo
function snap(p, d, W, H, r, eps) {
  const N = W * H, I = new Float32Array(N), a = new Float32Array(N), b = new Float32Array(N);
  for (let i = 0; i < N; i++) I[i] = (d[i * 4] * .299 + d[i * 4 + 1] * .587 + d[i * 4 + 2] * .114) / 255;
  for (let i = 0; i < N; i++) { a[i] = I[i] * p[i]; b[i] = I[i] * I[i]; }
  const mI = box(I, W, H, r), mp = box(p, W, H, r), mIp = box(a, W, H, r), mII = box(b, W, H, r);
  for (let i = 0; i < N; i++) { const k = (mIp[i] - mI[i] * mp[i]) / (mII[i] - mI[i] * mI[i] + eps); a[i] = k; b[i] = mp[i] - k * mI[i]; }
  const A = box(a, W, H, r), B = box(b, W, H, r);
  for (let i = 0; i < N; i++) A[i] = Math.min(1, Math.max(0, A[i] * I[i] + B[i]));
  return A;
}

// Keep the garment (and a second shoe, earring...), drop stray specks and other objects
function clean(m, W, H) {
  const N = W * H, id = new Int32Array(N), q = new Int32Array(N), size = [0], mid = [0];
  for (let s = 0; s < N; s++) {
    if (id[s] || m[s] < .35) continue;
    const c = size.length; let h = 0, t = 0, near = 0; q[t++] = s; id[s] = c;
    while (h < t) {
      const p = q[h++], x = p % W, y = (p / W) | 0;
      if (Math.abs(x / W - .5) < .3 && Math.abs(y / H - .5) < .35) near++;
      if (x > 0 && !id[p - 1] && m[p - 1] >= .35) { id[p - 1] = c; q[t++] = p - 1; }
      if (x < W - 1 && !id[p + 1] && m[p + 1] >= .35) { id[p + 1] = c; q[t++] = p + 1; }
      if (y > 0 && !id[p - W] && m[p - W] >= .35) { id[p - W] = c; q[t++] = p - W; }
      if (y < H - 1 && !id[p + W] && m[p + W] >= .35) { id[p + W] = c; q[t++] = p + W; }
    }
    size.push(t); mid.push(near);
  }
  let best = 0;
  for (let c = 1; c < size.length; c++) if (!best || size[c] + mid[c] > size[best] + mid[best]) best = c;
  if (!best) return 0;
  const keep = size.map((n, c) => c === best || (c && n > size[best] * .3 && mid[c] > 0));
  let left = 0;
  for (let i = 0; i < N; i++) if (keep[id[i]]) left++; else m[i] = 0;
  return left / N;
}

async function segment({ bitmap }) {
  const W = bitmap.width, H = bitmap.height, cv = new OffscreenCanvas(W, H), g = cv.getContext('2d', { willReadFrequently: true });
  g.drawImage(bitmap, 0, 0); bitmap.close();
  const first = await infer(cv, 0, 0, W, H);
  let m = stretch(first, W, H, 0, 0, W, H);
  // Second, closer look at just the garment for sharper edges
  const b = bounds(first, .4);
  if (b) {
    const px = (b[2] - b[0]) * .1 + .02, py = (b[3] - b[1]) * .1 + .02;
    const x = Math.max(0, b[0] - px) * W | 0, y = Math.max(0, b[1] - py) * H | 0;
    const w = Math.ceil(Math.min(1, b[2] + px) * W) - x, h = Math.ceil(Math.min(1, b[3] + py) * H) - y;
    if (w * h < W * H * .8) {
      const near = stretch(await infer(cv, x, y, w, h), W, H, x, y, w, h);
      for (let i = 0; i < m.length; i++) m[i] = near[i] * .7 + m[i] * .3;
    }
  }
  m = snap(m, g.getImageData(0, 0, W, H).data, W, H, Math.max(3, Math.round(Math.max(W, H) / 150)), 1e-3);
  const cover = clean(m, W, H), out = new Uint8Array(W * H);
  for (let i = 0; i < out.length; i++) out[i] = m[i] * 255;
  return { mask: out, cover };
}

let chain = Promise.resolve();
onmessage = e => {
  chain = chain.then(async () => {
    const { id, type } = e.data;
    try {
      if (type === 'init') { await init(e.data); postMessage({ id }); }
      else { const r = await segment(e.data); postMessage({ id, ...r }, [r.mask.buffer]); }
    } catch (err) { postMessage({ id, error: String(err?.message || err) }); }
  });
};
