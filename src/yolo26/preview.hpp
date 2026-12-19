#pragma once

#include <esp_camera.h>
#include <esp_http_server.h>

bool startObjectDetector(camera_fb_t *sample);
esp_err_t handleDetectionPreview(httpd_req_t *request);
esp_err_t handleObjectDetection(httpd_req_t *request);

constexpr char kDetectionPage[] = R"HTML(<!doctype html>
<html lang="ko">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WakeupSir 객체 인식</title>
<style>
body{font:1rem system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:52rem;background:#15191d;color:#f2f5f7}
h1{font-size:1.4rem}header{display:flex;align-items:center;justify-content:space-between;gap:1rem}
img,canvas{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#0a0d10;border-radius:.5rem}
[hidden]{display:none}
button{font:inherit;font-weight:650;border:0;border-radius:.4rem;background:#87e5bc;color:#142c24;padding:.65rem .9rem;white-space:nowrap}
button:disabled{opacity:.6}p{min-height:1.5rem;color:#b5c5d0}
</style>
<header><h1>WakeupSir 객체 인식</h1><div><button id="resume" hidden>미리보기</button> <button id="detect">객체 인식</button></div></header>
<p id="status" role="status">카메라 연결 중…</p>
<img id="preview" alt="WakeupSir 실시간 영상">
<canvas id="image" width="320" height="240" aria-label="객체 인식 결과" hidden></canvas>
<script>
const button = document.querySelector('#detect');
const resume = document.querySelector('#resume');
const statusLine = document.querySelector('#status');
const preview = document.querySelector('#preview');
const canvas = document.querySelector('#image');
const ctx = canvas.getContext('2d');
let live = false;
let retryTimer;
let previewSession = 0;

async function loadImage(response) {
  const url = URL.createObjectURL(await response.blob());
  try {
    const image = new Image();
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error('JPEG를 열 수 없습니다'));
      image.src = url;
    });
    return image;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function drawImage(image) {
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  ctx.drawImage(image, 0, 0);
  canvas.hidden = false;
  preview.hidden = true;
}

function connectStream() {
  const streamUrl = new URL(location.href);
  streamUrl.port = '81';
  streamUrl.pathname = '/stream';
  streamUrl.search = '?t=' + Date.now();
  preview.src = streamUrl.href;
}

preview.onerror = () => {
  if (!live) return;
  statusLine.textContent = '카메라 다시 연결 중…';
  clearTimeout(retryTimer);
  retryTimer = setTimeout(connectStream, 1000);
};

async function updateRate(session) {
  try {
    const response = await fetch('/fps', {cache:'no-store'});
    if (!response.ok) throw new Error(response.status);
    const rate = Number(await response.text());
    if (session === previewSession) {
      statusLine.textContent = rate ? `카메라 미리보기 · 320 × 240 · ${rate.toFixed(1)} fps` : '카메라 연결 중…';
    }
  } catch {
    if (session === previewSession) statusLine.textContent = '카메라 연결 끊김';
  }
  if (session === previewSession) setTimeout(() => updateRate(session), 1000);
}

function startPreview() {
  live = true;
  resume.hidden = true;
  canvas.hidden = true;
  preview.hidden = false;
  statusLine.textContent = '카메라 연결 중…';
  connectStream();
  updateRate(++previewSession);
}
resume.onclick = startPreview;
startPreview();

button.onclick = async () => {
  live = false;
  ++previewSession;
  clearTimeout(retryTimer);
  resume.hidden = true;
  button.disabled = true;
  statusLine.textContent = 'ESP32에서 객체 인식 중…';
  try {
    const response = await fetch('/detect', {cache:'no-store'});
    if (!response.ok) throw new Error(await response.text());
    const boxes = JSON.parse(response.headers.get('X-Detections'));
    const elapsed = Number(response.headers.get('X-Inference-Ms'));
    drawImage(await loadImage(response));
    ctx.font = 'bold 11px system-ui';
    ctx.lineWidth = 2;
    for (const {box:[x1,y1,x2,y2], label, score} of boxes) {
      const text = `${label} ${Math.round(score * 100)}%`;
      const y = Math.max(0, y1 - 15);
      const x = Math.min(x1, canvas.width - ctx.measureText(text).width - 8);
      ctx.strokeStyle = '#87e5bc';
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = '#142c24';
      ctx.fillRect(x, y, ctx.measureText(text).width + 8, 15);
      ctx.fillStyle = '#f2f5f7';
      ctx.fillText(text, x + 4, y + 11);
    }
    statusLine.textContent = `검출 ${boxes.length}개 · 추론 ${(elapsed / 1000).toFixed(2)}초`;
  } catch (error) {
    statusLine.textContent = '인식 실패 · ' + error.message;
  } finally {
    preview.removeAttribute('src');
    button.disabled = false;
    resume.hidden = false;
  }
};
</script></html>)HTML";
