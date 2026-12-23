const one = selector => document.querySelector(selector);
// Each polyline shows x over eight frames. Depth separates samples.
const ctx = one('canvas').getContext('2d');
ctx.scale(2,2);
const slider = one('[type=range]');
function draw() {
  const tracks = flowDemo.tracks[slider.value];
  const point = (frame, sample, x) => [65 + frame*59 + sample*7, 272 - sample*4 - x*49];
  function line(points, color, width) {
    ctx.beginPath();
    for (const p of points) ctx.lineTo(...p);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  ctx.clearRect(0,0,700,455);
  ctx.lineJoin = ctx.lineCap = 'round';
  for (let i=0;i<8;i++) line([point(i,0,0),point(i,23,0)],'#bac8f5',1);
  for (let j=23;j>=0;j--) {
    line([point(0,j,0),point(7,j,0)],'#cbd6f7',1);
    const points = tracks[j].map(([x],i) => point(i,j,x/flowDemo.scale));
    const color = j === 4 ? '#ff6926' : '#2626ccaa';
    line(points,color,j===4 ? 4 : 1.8);
    ctx.fillStyle = color;
    for (const [x,y] of points) {
      ctx.beginPath(); ctx.arc(x,y,j===4 ? 5.5 : 2.7,0,Math.PI*2); ctx.fill();
    }
  }
  ctx.fillStyle = '#1613bb';
  ctx.font = '600 18px monospace';
  ctx.fillText('FLOW MATCHING   /   24 条轨迹 × 8 帧',65,45);
  ctx.font = '16px sans-serif';
  ctx.fillText('↑ 水平位置 x',65,77);
  ctx.fillText('第 1 帧                         时间 →                         第 8 帧',65,395);
  one('output').textContent = '采样 ' + slider.value.padStart(2,'0') + ' / 32';
}
let timer;
function stop() {
  clearInterval(timer);
  timer = null;
  one('#play').textContent = '▶ ' + (+slider.value === 32 ? '回放采样' : '播放采样');
}
slider.oninput = () => { one('#play').dataset.started = '1'; stop(); draw(); };
one('#play').onclick = () => {
  if (timer) return stop();
  if (+slider.value === 32 || !one('#play').dataset.started) slider.value = 0;
  one('#play').dataset.started = '1';
  draw();
  one('#play').textContent = 'Ⅱ 暂停';
  timer = setInterval(() => {
    slider.stepUp(); draw();
    if (+slider.value === 32) stop();
  },130);
};
draw();
