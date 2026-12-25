#pragma once

constexpr char kAlarmPage[] = R"HTML(<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WakeupSir · 사람 알림</title>
<style>
body { margin: auto; padding: 1rem; max-width: 720px; background: #101b24; color: #f0f5fa; font: 18px system-ui }
header, section { display: flex; align-items: center; justify-content: space-between; gap: 1rem }
h1 { font-size: 1.4rem }
a { color: #b5d6ee }
button { padding: .8rem 1.4rem; font: inherit; font-weight: bold; border: 0; border-radius: .6rem; background: #87e5bc; color: #10231c }
button.running { background: #ffba91 }
canvas { display: block; margin: 1rem auto; width: 100%; max-height: 70vh; object-fit: contain; background: #081016; border-radius: .6rem }
</style>
<header><h1>사람 알림</h1><a href="/">객체 인식</a></header>
<section><span id="status" role="status">감지 대기 중</span><button>감지 시작</button></section>
<canvas width="640" height="480" aria-label="최근 인식 사진"></canvas>
<script>
const button = document.querySelector('button');
const statusLine = document.querySelector('#status');
const ctx = document.querySelector('canvas').getContext('2d');
let session = null;

function stop(message) {
  if (!session) return;
  session.controller.abort();
  session.audio.close();
  session = null;
  button.textContent = '감지 시작';
  button.classList.remove('running');
  statusLine.textContent = message;
}

async function showFrame(blob, boxes, current) {
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (session !== current) return;
    ctx.canvas.width = image.naturalWidth;
    ctx.canvas.height = image.naturalHeight;
    ctx.drawImage(image, 0, 0);
    ctx.lineWidth = 3;
    ctx.font = 'bold 20px system-ui';
    for (const {box: [x1,y1,x2,y2], label, score} of boxes) {
      ctx.fillStyle = ctx.strokeStyle = label === 'bed' ? '#ffb84d' : label === 'face' ? '#9dc8ff' : '#87e5bc';
      ctx.strokeRect(x1, y1, x2-x1, y2-y1);
      const text = (label === 'face' ? '얼굴' : label) + ' ' + Math.round(score*100) + '%';
      const y = Math.max(0, y1-26);
      ctx.fillRect(x1, y, ctx.measureText(text).width+10, 26);
      ctx.fillStyle = '#101b24';
      ctx.fillText(text, x1+5, y+21);
    }
  } finally {
    URL.revokeObjectURL(url);
  }
}

button.onclick = async () => {
  if (session) return stop('감지 중지');
  const Audio = window.AudioContext || window.webkitAudioContext;
  if (!Audio) {
    statusLine.textContent = '이 브라우저는 소리 재생을 지원하지 않습니다';
    return;
  }
  const audio = new Audio();
  const current = session = {audio, controller: new AbortController()};
  button.textContent = '중지';
  button.classList.add('running');
  statusLine.textContent = '인식 중…';
  try {
    const gain = audio.createGain();
    gain.gain.value = 0;
    gain.connect(audio.destination);
    const tone = audio.createOscillator();
    tone.frequency.value = 660;
    tone.connect(gain);
    tone.start();
    await audio.resume();
    while (session === current) {
      // Only guard against a stalled connection. Detection results control the tone.
      const timeout = setTimeout(() => current.controller.abort(), 20000);
      const response = await fetch('/detect', {
        cache: 'no-store', signal: current.controller.signal
      }).catch(error => {
        clearTimeout(timeout);
        throw error;
      });
      const blob = await response.blob().finally(() => clearTimeout(timeout));
      if (!response.ok) throw new Error('Detection failed');
      const boxes = JSON.parse(response.headers.get('X-Detections'));
      if (session !== current) return;
      const present = boxes.some(box => box.label === 'person' || box.label === 'face');
      gain.gain.value = present ? 0.15 : 0;
      const seconds = Number(response.headers.get('X-Inference-Ms')) / 1000;
      statusLine.textContent = (present ? '사람 있음 · 알림 켜짐' : '사람 없음') + ' · ' + seconds.toFixed(2) + '초';
      await showFrame(blob, boxes, current);
    }
  } catch {
    if (session === current) stop('감지 오류 · 연결을 확인하고 다시 시작하세요');
  }
};
window.addEventListener('pagehide', () => stop('감지 중지'));
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stop('감지 중지');
});
</script>
</html>
)HTML";
