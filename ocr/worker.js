// Liest Text auf Fotos: erst Textstellen suchen (det), dann jede Stelle
// gerade ausschneiden und lesen (rec). Läuft in einem eigenen Thread, damit
// die App dabei bedienbar bleibt.
import * as ort from './ort.min.js';

ort.env.wasm.numThreads = 1; // mehr Threads erlaubt GitHub Pages nicht
ort.env.logLevel = 'error';

const REC_HEIGHT = 48;
// Nur diese Zeichen kommen auf Etiketten vor, die uns interessieren. Das
// Modell kennt auch Chinesisch und würde Kratzer sonst so deuten.
const ALLOWED = /^[\x20-\x7eÀ-ÖØ-öø-ÿŒœŠšŽž°®™©²³µ–€℃℮]$/;

// Bei neuen Modelldateien die Nummer erhöhen, sonst bleiben die alten.
const CACHE = 'fluidtrack-ocr-1';

let models;

/** Lädt eine Datei nur beim ersten Mal, danach geht es ohne Internet. */
async function file(name) {
  const url = new URL(name, import.meta.url).href;
  let cache;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) return hit;
  } catch {
    cache = undefined; // Speicher gesperrt (z. B. privates Surfen)
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  await cache?.put(url, r.clone()).catch(() => {});
  return r;
}

async function load() {
  const [wasm, det, rec, dict] = await Promise.all(
    ['ort-wasm-simd-threaded.wasm', 'det.onnx', 'rec.onnx', 'dict.txt'].map(file),
  );
  ort.env.wasm.wasmBinary = await wasm.arrayBuffer();
  // Ausgabe 0 = "kein Zeichen", danach die Liste, zuletzt das Leerzeichen
  const chars = ['', ...(await dict.text()).replace(/\r/g, '').replace(/\n$/, '').split('\n'), ' '];
  const allowed = [0];
  chars.forEach((c, i) => i > 0 && ALLOWED.test(c) && allowed.push(i));
  const options = { executionProviders: ['wasm'] };
  return {
    det: await ort.InferenceSession.create(await det.arrayBuffer(), options),
    rec: await ort.InferenceSession.create(await rec.arrayBuffer(), options),
    chars,
    allowed,
  };
}

function canvas(w, h) {
  const c = new OffscreenCanvas(w, h);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  return [c, g];
}

/** Bildpunkte als Eingabe fürs Modell: BGR, Werte von -1 bis 1. */
function tensor(g, w, h) {
  const { data } = g.getImageData(0, 0, w, h);
  const n = w * h;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = data[4 * i + 2] / 127.5 - 1;
    out[n + i] = data[4 * i + 1] / 127.5 - 1;
    out[2 * n + i] = data[4 * i] / 127.5 - 1;
  }
  return new ort.Tensor('float32', out, [1, 3, h, w]);
}

function hull(points) {
  points.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (list) => {
    const h = [];
    for (const p of list) {
      while (h.length > 1 && cross(h[h.length - 2], h[h.length - 1], p) <= 0) h.pop();
      h.push(p);
    }
    h.pop();
    return h;
  };
  return [...half(points), ...half(points.slice().reverse())];
}

/** Kleinstes gedrehtes Rechteck: Mitte, Breite, Höhe, Winkel (-45° bis 45°). */
function minRect(points) {
  const h = hull(points);
  let best;
  for (let i = 0; i < h.length; i++) {
    const [ax, ay] = h[i];
    const [bx, by] = h[(i + 1) % h.length];
    const angle = Math.atan2(by - ay, bx - ax);
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const [x, y] of h) {
      const u = x * c + y * s;
      const v = y * c - x * s;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u);
      v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
    const area = (u1 - u0) * (v1 - v0);
    if (!best || area < best.area) {
      const u = (u0 + u1) / 2;
      const v = (v0 + v1) / 2;
      best = {
        area, angle, w: u1 - u0, h: v1 - v0,
        x: u * c - v * s, y: u * s + v * c,
      };
    }
  }
  let { angle, w, h: height } = best;
  while (angle > Math.PI / 4) { angle -= Math.PI / 2; [w, height] = [height, w]; }
  while (angle <= -Math.PI / 4) { angle += Math.PI / 2; [w, height] = [height, w]; }
  return { x: best.x, y: best.y, w, h: height, angle };
}

/** Sucht Textstellen in [source]; Koordinaten in Pixeln von [source]. */
async function detect(source, longSide) {
  const f = longSide / Math.max(source.width, source.height);
  const w = Math.max(32, Math.round((source.width * f) / 32) * 32);
  const h = Math.max(32, Math.round((source.height * f) / 32) * 32);
  const [, g] = canvas(w, h);
  g.drawImage(source, 0, 0, w, h);
  const result = await models.det.run({ [models.det.inputNames[0]]: tensor(g, w, h) });
  const map = result[models.det.outputNames[0]].data;
  const seen = new Uint8Array(w * h);
  const boxes = [];
  for (let start = 0; start < w * h; start++) {
    if (seen[start] || map[start] <= 0.3) continue;
    const stack = [start];
    const edge = [];
    let sum = 0;
    let count = 0;
    seen[start] = 1;
    while (stack.length) {
      const p = stack.pop();
      const x = p % w;
      const y = (p - x) / w;
      sum += map[p];
      count++;
      let inner = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const q = ny * w + nx;
          if (map[q] <= 0.3) continue;
          inner++;
          if (!seen[q]) { seen[q] = 1; stack.push(q); }
        }
      }
      if (inner < 9) edge.push([x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]);
    }
    if (count < 12 || sum / count < 0.5) continue;
    const r = minRect(edge);
    // Das Modell markiert nur den Kern der Zeile, der Rand kommt hier dazu.
    const grow = (r.w * r.h * 1.6) / (r.w + r.h);
    boxes.push({
      x: (r.x * source.width) / w,
      y: (r.y * source.height) / h,
      w: ((r.w + grow) * source.width) / w,
      h: ((r.h + grow) * source.height) / h,
      angle: r.angle,
    });
  }
  return boxes;
}

async function read(source, box, turn = 0) {
  const upright = turn === 0 ? box : { ...box, w: box.h, h: box.w, angle: box.angle + turn };
  const f = REC_HEIGHT / upright.h;
  const w = Math.max(16, Math.min(1200, Math.round(upright.w * f)));
  const width = Math.max(96, Math.ceil((w + 8) / 32) * 32);
  const [, g] = canvas(width, REC_HEIGHT);
  g.fillStyle = '#808080';
  g.fillRect(0, 0, width, REC_HEIGHT);
  g.save();
  g.beginPath();
  g.rect(0, 0, w, REC_HEIGHT);
  g.clip();
  g.translate(w / 2, REC_HEIGHT / 2);
  g.scale(w / upright.w, f);
  g.rotate(-upright.angle);
  g.drawImage(source, -upright.x, -upright.y);
  g.restore();
  const result = await models.rec.run({
    [models.rec.inputNames[0]]: tensor(g, width, REC_HEIGHT),
  });
  const { data, dims } = result[models.rec.outputNames[0]];
  const [, steps, classes] = dims;
  let text = '';
  let sum = 0;
  let count = 0;
  let last = 0;
  for (let t = 0; t < steps; t++) {
    let best = 0;
    let p = -1;
    for (const c of models.allowed) {
      const v = data[t * classes + c];
      if (v > p) { p = v; best = c; }
    }
    if (best !== 0 && best !== last) {
      text += models.chars[best];
      sum += p;
      count++;
    }
    last = best;
  }
  return {
    text: text.replaceAll('℃', '°C').trim(),
    height: upright.h,
    confidence: count ? (100 * sum) / count : 0,
    x: upright.x, y: upright.y, w: upright.w, angle: upright.angle,
  };
}

/**
 * "5 kg" steht oft als große Zahl mit winziger Einheit da und wird dann als
 * "59" gelesen. Hier wird die Einheit rechts unten einzeln vergrößert.
 */
async function readAmount(source, box) {
  const part = (x0, x1, y0, y1) => {
    const u = ((x0 + x1) / 2 - 0.5) * box.w;
    const v = ((y0 + y1) / 2 - 0.5) * box.h;
    const c = Math.cos(box.angle);
    const s = Math.sin(box.angle);
    return {
      x: box.x + u * c - v * s, y: box.y + u * s + v * c,
      w: (x1 - x0) * box.w, h: (y1 - y0) * box.h, angle: box.angle,
    };
  };
  let best;
  for (const split of [0.4, 0.5, 0.6, 0.7]) {
    for (const top of [0.35, 0.5]) {
      const unit = await read(source, part(split, 1.05, top, 1));
      if (!/^(kg|ml|ltr\.?|liter|L)$/i.test(unit.text) || unit.text === 'l') continue;
      if (unit.confidence < 80 || unit.confidence < (best?.confidence ?? 0)) continue;
      const number = await read(source, part(0, split, 0, 1));
      if (!/^\d{1,4}$/.test(number.text) || number.confidence < 80) continue;
      best = {
        ...number,
        text: `${number.text} ${unit.text}`,
        confidence: Math.min(number.confidence, unit.confidence),
      };
    }
  }
  return best;
}

async function readAll(source, longSide, limit) {
  const lines = [];
  // Die größten Stellen reichen, Kleingedrucktes interessiert nicht.
  const boxes = (await detect(source, longSide))
    .filter((b) => Math.min(b.w, b.h) >= 8)
    .sort((a, b) => Math.min(b.w, b.h) - Math.min(a.w, a.h))
    .slice(0, limit);
  for (const b of boxes) {
    if (b.h > b.w * 1.5) {
      // Hochkant: von beiden Seiten lesen, das Bessere zählt.
      const a = await read(source, b, Math.PI / 2);
      const c = await read(source, b, -Math.PI / 2);
      lines.push(a.confidence > c.confidence ? a : c);
    } else {
      lines.push(await read(source, b));
    }
  }
  return lines.filter((l) => l.text && l.confidence >= 50);
}

/** Ergänzt fehlende Einheiten bei den größten kurzen Zahlen. */
async function fixAmounts(source, lines) {
  const numbers = lines
    .filter((l) => /^\d\S{0,3}$/.test(l.text) && l.w < 3.5 * l.height)
    .sort((a, b) => b.height - a.height)
    .slice(0, 2);
  for (const l of numbers) {
    const amount = await readAmount(source, { ...l, h: l.height });
    if (amount) lines[lines.indexOf(l)] = amount;
  }
  return lines;
}

function median(values) {
  const v = values.slice().sort((a, b) => a - b);
  return v[v.length >> 1];
}

/** Schneidet den Bereich mit dem Text aus und stellt ihn gerade. */
function straighten(image, lines) {
  const good = lines.filter((l) => l.confidence >= 85 && l.text.length >= 4);
  if (good.length < 2) return null;
  const angle = median(good.map((l) => l.angle));
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (const l of good) {
    const u = l.x * c + l.y * s;
    const v = l.y * c - l.x * s;
    u0 = Math.min(u0, u - l.w / 2); u1 = Math.max(u1, u + l.w / 2);
    v0 = Math.min(v0, v - l.height); v1 = Math.max(v1, v + l.height);
  }
  const pad = 0.08 * Math.max(u1 - u0, v1 - v0);
  u0 -= pad; u1 += pad; v0 -= pad; v1 += pad;
  const f = Math.min(3, 1600 / Math.max(u1 - u0, v1 - v0));
  const [out, g] = canvas(Math.round((u1 - u0) * f), Math.round((v1 - v0) * f));
  g.scale(f, f);
  g.translate(-u0, -v0);
  g.rotate(-angle);
  g.drawImage(image, 0, 0);
  return out;
}

async function readLabel(bytes) {
  models ??= await load();
  const image = await createImageBitmap(new Blob([bytes]));
  try {
    const first = await readAll(image, Math.min(1280, Math.max(image.width, image.height)), 16);
    const label = straighten(image, first);
    if (!label) return fixAmounts(image, first);
    // Zweiter Durchgang nur auf dem Etikett: größer und gerade.
    const second = await readAll(
      label, 1280, 24);
    if (second.length < 2) return fixAmounts(image, first);
    return fixAmounts(label, second);
  } finally {
    image.close();
  }
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const lines = await readLabel(data.bytes);
      self.postMessage({ id: data.id, lines });
    } catch (e) {
      self.postMessage({ id: data.id, error: String(e) });
    }
  });
};
