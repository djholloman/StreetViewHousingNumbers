'use strict';
const $ = id => document.getElementById(id);
const DIGITS = [...Array(10).keys()];
let data = null, selected = 0, busy = false, active = null;
const trained = [];

// Architectures and training settings match svhn_digit_recognition.py
const init = () => ({ kernelInitializer: tf.initializers.glorotUniform({ seed: 42 }) });
const dense = (units, activation, extra = {}) => tf.layers.dense({ units, activation, ...init(), ...extra });
const conv = (filters, extra = {}) => tf.layers.conv2d({ filters, kernelSize: 3, padding: 'same', ...init(), ...extra });
const leaky = () => tf.layers.leakyReLU({ alpha: 0.1 });
const pool = () => tf.layers.maxPooling2d({ poolSize: 2 });
const norm = () => tf.layers.batchNormalization();
const drop = rate => tf.layers.dropout({ rate, seed: 42 });
const out = () => dense(10, 'softmax');
const flatIn = { inputShape: [1024] }, imgIn = { inputShape: [32, 32, 1] };

const MODELS = [
  { name: 'ANN 1', note: 'Two small dense layers', epochs: 20, batch: 128, lr: 0.001, flat: true,
    layers: () => [dense(64, 'relu', flatIn), dense(32, 'relu'), out()] },
  { name: 'ANN 2', note: 'Deeper, with dropout and batch norm', epochs: 30, batch: 128, lr: 0.0005, flat: true,
    layers: () => [dense(256, 'relu', flatIn), dense(128, 'relu'), drop(0.2), dense(64, 'relu'), dense(64, 'relu'), dense(32, 'relu'), norm(), out()] },
  { name: 'CNN 1', note: 'Two convolution layers', epochs: 20, batch: 32, lr: 0.001,
    layers: () => [conv(16, imgIn), leaky(), conv(32), leaky(), pool(), tf.layers.flatten(), dense(32), leaky(), out()] },
  { name: 'CNN 2', note: 'Four convolutions, batch norm, dropout', epochs: 30, batch: 128, lr: 0.001,
    layers: () => [conv(16, imgIn), leaky(), conv(32), leaky(), pool(), norm(), conv(32), leaky(), conv(64), leaky(), pool(), norm(), tf.layers.flatten(), dense(32), leaky(), drop(0.5), out()] }
];

function controls() {
  $('train').disabled = busy || !data;
  $('stop').disabled = !busy || !active;
  $('file').disabled = $('size').disabled = $('builtin').disabled = busy;
  $('random').disabled = $('photo').disabled = busy || !trained[selected];
  [...$('models').children].forEach(b => b.disabled = busy);
}

function choose(i) {
  selected = i;
  [...$('models').children].forEach((b, j) => b.setAttribute('aria-pressed', i === j));
  const m = MODELS[i];
  const net = tf.sequential({ layers: m.layers() });
  const lines = [];
  net.summary(70, undefined, s => lines.push(s));
  net.dispose();
  $('summary').textContent = lines.join('\n') + `\n${m.epochs} epochs, batch ${m.batch}, learning rate ${m.lr}, 20% validation`;
  $('chart').innerHTML = $('progress').textContent = '';
  $('results').hidden = true;
  if (trained[i]) { chart(trained[i].hist, m.epochs); report(trained[i].cm); }
  clearRead(); controls();
}

function draw(canvas, pixels) {
  const img = new ImageData(32, 32);
  for (let i = 0; i < 1024; i++) {
    img.data.set([pixels[i] * 255, pixels[i] * 255, pixels[i] * 255, 255], i * 4);
  }
  canvas.getContext('2d').putImageData(img, 0, 0);
}

// Built-in data: each part is gzipped bytes of [train pixels][test pixels][train labels][test labels]
const PARTS = [[4000, 1714], [8000, 3429], [15000, 6428], [15000, 6429]];
let ownFile = null;

async function builtin(limit) {
  const count = limit === 4000 ? 1 : limit === 12000 ? 2 : PARTS.length;
  const used = PARTS.slice(0, count);
  const make = k => {
    const n = used.reduce((s, p) => s + p[k], 0);
    return { n, px: new Float32Array(n * 1024), y: [] };
  };
  const train = make(0), test = make(1);
  let a = 0, b = 0;
  for (let i = 0; i < count; i++) {
    $('status').textContent = `Downloading built-in data, part ${i + 1} of ${count}…`;
    const res = await fetch(`data/part${i}.bin.gz`);
    if (!res.ok) throw new Error(`data/part${i}.bin.gz returned ${res.status}.`);
    let bytes = new Uint8Array(await res.arrayBuffer());
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    }
    const [n, m] = PARTS[i], end = (n + m) * 1024;
    if (bytes.length !== end + n + m) throw new Error(`data/part${i}.bin.gz is incomplete.`);
    for (let j = 0; j < n * 1024; j++) train.px[a * 1024 + j] = bytes[j] / 255;
    for (let j = 0; j < m * 1024; j++) test.px[b * 1024 + j] = bytes[n * 1024 + j] / 255;
    for (let j = 0; j < n; j++) train.y.push(bytes[end + j]);
    for (let j = 0; j < m; j++) test.y.push(bytes[end + n + j]);
    a += n; b += m;
  }
  return { train, test };
}

async function fromFile(file, limit) {
  $('status').textContent = 'Reading file…';
  let h5, FS;
  try {
    FS = (await h5wasm.ready).FS;
    FS.writeFile('data.h5', new Uint8Array(await file.arrayBuffer()));
    h5 = new h5wasm.File('data.h5', 'r');
    const split = (name, max) => {
      const x = h5.get('X_' + name), y = h5.get('y_' + name);
      if (!x || !y) throw new Error(`The file has no X_${name} or y_${name} dataset.`);
      const n = max ? Math.min(max, x.shape[0]) : x.shape[0];
      const raw = x.value, px = new Float32Array(n * 1024);
      for (let i = 0; i < px.length; i++) px[i] = Number(raw[i]) / 255;
      return { n, px, y: Array.from(y.value.slice(0, n), Number) };
    };
    return { train: split('train', limit), test: split('test', limit && Math.round(limit * 3 / 7)) };
  } finally {
    if (h5) h5.close();
    try { FS.unlink('data.h5'); } catch {}
  }
}

async function load(file) {
  busy = true; ownFile = file; controls();
  data = null;
  trained.forEach(t => t && t.model.dispose());
  trained.length = 0;
  $('samples').replaceChildren();
  try {
    const limit = +$('size').value;
    data = file ? await fromFile(file, limit) : await builtin(limit);
    $('status').textContent = `${file ? file.name : 'Built-in SVHN data'}: ${data.train.n.toLocaleString()} training and ${data.test.n.toLocaleString()} test images ready.`;
    $('samples').replaceChildren(...DIGITS.map(i => {
      const fig = document.createElement('figure'), c = document.createElement('canvas');
      c.width = c.height = 32;
      draw(c, data.train.px.subarray(i * 1024, (i + 1) * 1024));
      fig.append(c, document.createElement('br'), String(data.train.y[i]));
      return fig;
    }));
  } catch (e) {
    $('status').textContent = `Could not load the data. ${e.message}`;
  } finally {
    busy = false; choose(selected);
  }
}

function tensor(split, flat) {
  return flat ? tf.tensor2d(split.px, [split.n, 1024]) : tf.tensor4d(split.px, [split.n, 32, 32, 1]);
}

async function train() {
  const i = selected, m = MODELS[i];
  busy = true;
  if (trained[i]) { trained[i].model.dispose(); trained[i] = null; }
  $('results').hidden = true; clearRead();
  let model, x, y, xt;
  const hist = { acc: [], val: [] };
  try {
    model = tf.sequential({ layers: m.layers() });
    model.compile({ optimizer: tf.train.adam(m.lr, 0.9, 0.999, 1e-7), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    active = model; controls();
    x = tensor(data.train, m.flat);
    y = tf.tidy(() => tf.oneHot(tf.tensor1d(data.train.y, 'int32'), 10).toFloat());
    $('progress').textContent = 'Training. Keep this tab open and visible.';
    await model.fit(x, y, { epochs: m.epochs, batchSize: m.batch, validationSplit: 0.2, shuffle: true,
      callbacks: { onEpochEnd: async (e, logs) => {
        hist.acc.push(logs.acc); hist.val.push(logs.val_acc);
        $('progress').textContent = `Epoch ${e + 1} of ${m.epochs}: training ${pct(logs.acc)}, validation ${pct(logs.val_acc)}`;
        chart(hist, m.epochs);
        await tf.nextFrame();
      } } });
    $('progress').textContent += '. Testing…';
    xt = tensor(data.test, m.flat);
    const pred = tf.tidy(() => model.predict(xt, { batchSize: 256 }).argMax(-1));
    const labels = await pred.data(); pred.dispose();
    const cm = DIGITS.map(() => Array(10).fill(0));
    data.test.y.forEach((actual, k) => cm[actual][labels[k]]++);
    trained[i] = { model, hist, cm };
    report(cm);
    $('progress').textContent = `${m.name} is ready after ${hist.acc.length} epochs.`;
  } catch (e) {
    $('progress').textContent = `Training failed: ${e.message}. Reload the page and try fewer images.`;
    if (model) model.dispose();
  } finally {
    tf.dispose([x, y, xt].filter(Boolean));
    active = null; busy = false; controls();
  }
}

const pct = v => (v * 100).toFixed(1) + '%';

function chart(h, epochs) {
  const all = h.acc.concat(h.val), lo = Math.max(0, Math.floor(Math.min(...all) * 10) / 10);
  const px = e => 44 + e * 540 / (epochs - 1), py = v => 210 - (v - lo) / (1 - lo) * 190;
  const line = (a, color, dash) => `<polyline fill="none" stroke="${color}" stroke-width="3" stroke-dasharray="${dash}" points="${a.map((v, e) => `${px(e)},${py(v)}`).join(' ')}"/>` +
    a.map((v, e) => `<circle cx="${px(e)}" cy="${py(v)}" r="2.5" fill="${color}"/>`).join('');
  const grid = [lo, (lo + 1) / 2, 1].map(v => `<path d="M44 ${py(v)}H584" stroke="var(--line)"/><text x="0" y="${py(v) + 4}">${Math.round(v * 100)}%</text>`).join('');
  $('chart').innerHTML = `<svg viewBox="0 0 600 240" role="img" aria-label="Accuracy by epoch">${grid}${line(h.acc, 'var(--link)', '')}${line(h.val, 'var(--brass)', '7 4')}<text x="44" y="232">Epoch 1</text><text x="584" y="232" text-anchor="end">${epochs}</text></svg><p>Solid: training accuracy. Dashed: validation accuracy.</p>`;
}

function report(cm) {
  const sum = a => a.reduce((s, v) => s + v, 0);
  const total = sum(cm.map(sum)), correct = sum(DIGITS.map(d => cm[d][d]));
  const rows = DIGITS.map(d => {
    const support = sum(cm[d]), predicted = sum(cm.map(r => r[d]));
    const p = predicted ? cm[d][d] / predicted : 0, r = support ? cm[d][d] / support : 0;
    return [d, p, r, p + r ? 2 * p * r / (p + r) : 0, support];
  });
  $('score').textContent = `Accuracy ${pct(correct / total)} on ${total.toLocaleString()} test images.`;
  $('report').innerHTML = '<tr><th>Digit<th>Precision<th>Recall<th>F1<th>Images</tr>' +
    rows.map(([d, p, r, f, s]) => `<tr><th>${d}<td>${p.toFixed(2)}<td>${r.toFixed(2)}<td>${f.toFixed(2)}<td>${s}</tr>`).join('');
  const max = Math.max(1, ...cm.flat());
  $('matrix').innerHTML = '<tr><th>' + DIGITS.map(d => `<th>${d}`).join('') + '</tr>' +
    cm.map((r, a) => `<tr><th>${a}` + r.map(v => `<td style="background:rgba(184,137,43,${(v / max * 0.75).toFixed(2)})">${v}`).join('') + '</tr>').join('');
  $('results').hidden = false;
}

function clearRead() {
  $('plate').textContent = '?';
  $('verdict').textContent = '';
  $('bars').innerHTML = '';
  $('preview').getContext('2d').clearRect(0, 0, 32, 32);
}

function read(pixels, actual) {
  draw($('preview'), pixels);
  const m = MODELS[selected];
  const probs = tf.tidy(() => trained[selected].model.predict(tensor({ n: 1, px: pixels }, m.flat)).dataSync());
  const best = probs.indexOf(Math.max(...probs));
  $('plate').textContent = best;
  $('verdict').textContent = `${m.name} reads ${best} (${pct(probs[best])}).` + (actual === undefined ? '' : ` The label is ${actual}.`);
  $('bars').innerHTML = DIGITS.map(d => `<div class="bar"><span>${d}</span><span><i style="width:${probs[d] * 100}%"></i></span><span>${pct(probs[d])}</span></div>`).join('');
}

$('models').append(...MODELS.map((m, i) => {
  const b = document.createElement('button');
  b.innerHTML = `${m.name}<small>${m.note}</small>`;
  b.onclick = () => choose(i);
  return b;
}));
$('file').onchange = e => e.target.files[0] && load(e.target.files[0]);
$('size').onchange = () => load(ownFile);
$('builtin').onclick = () => { $('file').value = ''; load(null); };
$('train').onclick = train;
$('stop').onclick = () => { if (active) active.stopTraining = true; };
$('random').onclick = () => {
  const k = Math.floor(Math.random() * data.test.n);
  read(data.test.px.slice(k * 1024, (k + 1) * 1024), data.test.y[k]);
};
$('photo').onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const img = await createImageBitmap(file), side = Math.min(img.width, img.height);
    const g = Object.assign(document.createElement('canvas'), { width: 32, height: 32 }).getContext('2d');
    g.drawImage(img, (img.width - side) / 2, (img.height - side) / 2, side, side, 0, 0, 32, 32);
    const rgba = g.getImageData(0, 0, 32, 32).data;
    read(Float32Array.from({ length: 1024 }, (_, i) => (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255));
  } catch {
    $('verdict').textContent = 'That image could not be opened. Try a JPG or PNG.';
  }
  e.target.value = '';
};
choose(0);
load(null);
