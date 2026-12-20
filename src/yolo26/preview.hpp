#pragma once

#include <esp_camera.h>
#include <esp_http_server.h>

bool startObjectDetector(camera_fb_t *sample, unsigned &elapsedMs);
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
<header><h1>WakeupSir 객체 인식</h1><div><button id="resume" hidden>미리보기</button> <button id="save">사진 저장</button> <button id="detect">객체 인식</button></div></header>
<p id="status" role="status">카메라 연결 중…</p>
<img id="preview" alt="WakeupSir 실시간 영상">
<canvas id="image" width="320" height="240" aria-label="객체 인식 결과" hidden></canvas>
<script>
const button = document.querySelector('#detect');
const saveButton = document.querySelector('#save');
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
      const size = preview.naturalWidth ? ` · ${preview.naturalWidth} × ${preview.naturalHeight}` : '';
      statusLine.textContent = rate ? `카메라 미리보기${size} · ${rate.toFixed(1)} fps` : '카메라 연결 중…';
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
saveButton.onclick = async () => {
  saveButton.disabled = true;
  try {
    const response = await fetch('/image', {cache:'no-store'});
    if (!response.ok) throw new Error(await response.text());
    const url = URL.createObjectURL(await response.blob());
    const d = new Date();
    const pad = n => String(n).padStart(2, '0');
    const name = `wakeupsir-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.jpg`;
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    statusLine.textContent = '사진 저장 실패 · ' + error.message;
  } finally {
    saveButton.disabled = false;
  }
};
startPreview();
window.addEventListener('pagehide', () => {
  ++previewSession;
  clearTimeout(retryTimer);
  preview.removeAttribute('src');
});
window.addEventListener('pageshow', event => {
  if (event.persisted && live) startPreview();
});

button.onclick = async () => {
  live = false;
  ++previewSession;
  clearTimeout(retryTimer);
  resume.hidden = true;
  button.disabled = true;
  statusLine.textContent = 'ESP32에서 객체 인식 중…';
  try {
    const response = await fetch('/detect?series=1', {cache:'no-store'});
    if (!response.ok) throw new Error(await response.text());
    const boxes = JSON.parse(response.headers.get('X-Detections'));
    const elapsed = Number(response.headers.get('X-Inference-Ms'));
    const series = JSON.parse(response.headers.get('X-Detection-Series'));
    drawImage(await loadImage(response));
    ctx.font = 'bold 12px system-ui';
    for (const {box:[x1,y1,x2,y2], label, score, votes} of boxes) {
      const confirmed = !votes || votes >= 2;
      const color = label === 'bed' ? '#ffb84d' : '#87e5bc';
      const voteText = votes && series ? ` (${votes}/${series.samples})` : '';
      const text = `${label} ${Math.round(score * 100)}%${voteText}`;
      const y = Math.max(0, y1 - 17);
      const w = ctx.measureText(text).width + 8;
      const x = Math.max(0, Math.min(x1, canvas.width - w));
      ctx.save();
      ctx.lineWidth = confirmed ? 3 : 1.5;
      if (!confirmed) ctx.setLineDash([5, 4]);
      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.restore();
      ctx.fillStyle = label === 'bed' ? '#332208' : '#142c24';
      ctx.fillRect(x, y, w, 17);
      ctx.fillStyle = '#f2f5f7';
      ctx.fillText(text, x + 4, y + 12);
    }
    if (series) {
      const personVerdict = series.personConfirmed ? '사람 있음' :
        series.personFrames >= 1 ? '사람 후보(1장)' : '사람 없음';
      const bedVerdict = series.bedConfirmed ? '침대 있음' :
        series.bedFrames >= 1 ? '침대 후보(1장)' : '침대 없음';
      const exitText = series.earlyExit ? ` · 조기 확정(${series.samples}/${series.captured}장)` : ` · ${series.samples}/${series.captured || series.samples}장`;
      statusLine.textContent = `${personVerdict} (${series.personFrames}/${series.samples}) · ${bedVerdict} (${series.bedFrames}/${series.samples})${exitText} · ${series.model} · 평균 추론 ${(series.avgInferenceMs / 1000).toFixed(2)}초 · 총 ${(series.durationMs / 1000).toFixed(1)}초 · 표시 ${series.representative}번`;
    } else {
      statusLine.textContent = `검출 ${boxes.length}개 · 추론 ${(elapsed / 1000).toFixed(2)}초`;
    }
  } catch (error) {
    statusLine.textContent = '인식 실패 · ' + error.message;
  } finally {
    preview.removeAttribute('src');
    button.disabled = false;
    resume.hidden = false;
  }
};
</script></html>)HTML";
