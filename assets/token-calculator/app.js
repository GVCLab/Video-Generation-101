'use strict';

function estimate(p) {
  const t = p.first ? 1 + Math.ceil((p.frames - 1) / p.rt) : Math.ceil(p.frames / p.rt);
  const h = Math.ceil(p.height / p.rs);
  const w = Math.ceil(p.width / p.rs);
  const tp = Math.ceil(t / p.pt);
  const hp = Math.ceil(h / p.ph);
  const wp = Math.ceil(w / p.pw);
  const pixels = p.width * p.height * p.frames;
  const n = BigInt(tp) * BigInt(hp) * BigInt(wp);
  const s = BigInt(hp) * BigInt(wp);
  const full = n * n;
  const factor = BigInt(tp) * s ** 2n + s * BigInt(tp) ** 2n;
  return {t, h, w, tp, hp, wp, pixels, n, full, factor,
    scores: full * BigInt(p.heads) * BigInt(p.bytes),
    macs: 2n * full * BigInt(p.dim) * BigInt(p.nfe)};
}

if (typeof module !== 'undefined') module.exports = {estimate};
if (typeof document !== 'undefined') {
  const form = document.querySelector('#controls');
  const common = {width:1280, height:720, frames:81, fps:24, rt:4, rs:8, channels:16,
    pt:1, ph:2, pw:2, first:true, dim:3072, heads:24, bytes:2, nfe:30};
  const presets = {
    short: {width:832, height:480, frames:49, fps:16, dim:1536, heads:12, nfe:20},
    lesson: {}, hd: {width:1920, height:1080, frames:121, nfe:40}, long: {frames:1441}
  };
  const fmt = new Intl.NumberFormat('zh-CN', {maximumFractionDigits:2});
  const f = n => fmt.format(n);
  const put = (id, text) => {document.getElementById(id).textContent = text;};
  const buttons = [...form.querySelectorAll('[data-preset]')];
  function render() {
    const p = Object.fromEntries(Object.keys(common).map(k => [k, k === 'first' ?
      form.elements[k].checked : Number(form.elements[k].value)]));
    const valid = form.checkValidity() && p.dim % p.heads === 0;
    document.getElementById('results').hidden = !valid;
    put('error', valid ? '' : '请填写范围内的数值，并让网络宽度能被注意力头数整除。');
    if (!valid) return;
    const v = estimate(p);
    const rawBytes = v.pixels * 3;
    put('tokens', f(v.n));
    put('formula', `${v.tp} × ${v.hp} × ${v.wp} = ${f(v.n)}`);
    put('raw', `${f(v.pixels)} 个像素 · ${f(rawBytes / 1e6)} MB（${f(rawBytes / 2**20)} MiB）`);
    put('duration', `${f(p.frames / p.fps)} 秒（恒定帧率）`);
    put('latent', `[${v.t}, ${v.h}, ${v.w}, ${p.channels}]`);
    const gridRatio = v.pixels / (v.t * v.h * v.w);
    put('ratios', `${f(gridRatio)} : 1 / ${f(gridRatio * 3 / (p.channels * p.bytes))} : 1`);
    put('full', f(v.full)); put('factor', f(v.factor));
    const full = Number(v.full), factor = Number(v.factor), max = Math.max(full, factor);
    document.querySelector('.bar span').style.width = `${100 * full / max}%`;
    document.getElementById('factor-bar').style.width = `${100 * factor / max}%`;
    put('reduction', `完整 / 分解的配对数比为 ${f(full / factor)} : 1。`);
    put('scores', `${f(Number(v.scores) / 2**30)} GiB（${f(v.scores)} 字节）`);
    put('macs', `${f(v.macs)} MAC`);
  }
  function select(button) {
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
  }
  buttons.forEach(button => button.addEventListener('click', () => {
    for (const [key, value] of Object.entries({...common, ...presets[button.dataset.preset]})) {
      if (key === 'first') form.elements[key].checked = value;
      else form.elements[key].value = value;
    }
    select(button);
    render();
  }));
  form.addEventListener('submit', event => event.preventDefault());
  form.addEventListener('input', () => {select(null); render();});
  select(buttons[1]);
  render();
}
