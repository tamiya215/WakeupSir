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
h1{font-size:1.4rem}header{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
img,canvas{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#0a0d10;border-radius:.5rem}
#results{display:grid;gap:1rem}
#results figure{min-width:0;margin:0}
#results figcaption{margin:.4rem 0 0;color:#b5c5d0;font-size:.9rem}
@media(min-width:38rem){#results{grid-template-columns:repeat(2,minmax(0,1fr))}}
[hidden]{display:none}
button{font:inherit;font-weight:650;border:0;border-radius:.4rem;background:#87e5bc;color:#142c24;padding:.65rem .9rem;white-space:nowrap}
button:disabled{opacity:.6}p{min-height:1.5rem;color:#b5c5d0}
</style>
<header><h1>WakeupSir 객체 인식</h1><div><a href="/alarm" style="color:inherit">사람 알림</a> <button id="resume" hidden>미리보기</button> <button id="save">사진 저장</button> <button id="detect">객체 인식</button></div></header>
<label><input type="checkbox" id="full-series"> 10장 모두 추론</label>
<p id="status" role="status">카메라 연결 중…</p>
<img id="preview" alt="WakeupSir 실시간 영상">
<section id="results" aria-label="프레임별 객체 인식 결과" hidden></section>
<script>
const button = document.querySelector('#detect');
const fullSeries = document.querySelector('#full-series');
const saveButton = document.querySelector('#save');
const resume = document.querySelector('#resume');
const statusLine = document.querySelector('#status');
const preview = document.querySelector('#preview');
const gallery = document.querySelector('#results');
let live = false;
let retryTimer;
let previewSession = 0;

async function loadImage(jpeg) {
  const url = URL.createObjectURL(jpeg);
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
  gallery.hidden = true;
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

async function readDetection(response) {
  if (!response.headers.get('Content-Type')?.startsWith('application/octet-stream')) {
    return {
      series: JSON.parse(response.headers.get('X-Detection-Series')),
      frames: [{
        jpeg: await response.blob(),
        boxes: JSON.parse(response.headers.get('X-Detections')),
        inferenceMs: Number(response.headers.get('X-Inference-Ms')),
        attempted: true,
        inferred: true
      }]
    };
  }
  const payload = new Uint8Array(await response.arrayBuffer());
  const newline = payload.indexOf(10);
  if (newline < 0) throw new Error('프레임 정보가 없습니다');
  const {series, frames} = JSON.parse(new TextDecoder().decode(payload.subarray(0, newline)));
  if (frames.length !== series.captured) throw new Error('촬영 장수가 일치하지 않습니다');
  let start = newline + 1;
  for (const frame of frames) {
    const end = start + frame.bytes;
    if (!Number.isSafeInteger(frame.bytes) || frame.bytes <= 0 || end > payload.length) {
      throw new Error('JPEG 전송이 중단됐습니다');
    }
    frame.jpeg = new Blob([payload.subarray(start, end)], {type:'image/jpeg'});
    start = end;
  }
  if (start !== payload.length) throw new Error('JPEG 전송 크기가 일치하지 않습니다');
  return {series, frames};
}

async function renderFrame(frame, index) {
  const figure = document.createElement('figure');
  const caption = document.createElement('figcaption');
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const image = await loadImage(frame.jpeg);
  const position = `${index + 1}번 프레임`;
  canvas.setAttribute('aria-label', position);
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  ctx.drawImage(image, 0, 0);
  ctx.font = 'bold 20px system-ui';
  for (const {box:[x1,y1,x2,y2], label, score} of frame.boxes) {
    const color = label === 'bed' ? '#ffb84d' : label === 'face' ? '#9dc8ff' : '#87e5bc';
    const text = `${label === 'face' ? '얼굴' : label} ${Math.round(score * 100)}%`;
    const y = Math.max(0, y1 - 26);
    const w = ctx.measureText(text).width + 10;
    const x = Math.max(0, Math.min(x1, canvas.width - w));
    ctx.lineWidth = 3;
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = label === 'bed' ? '#332208' : '#142c24';
    ctx.fillRect(x, y, w, 26);
    ctx.fillStyle = '#f2f5f7';
    ctx.fillText(text, x + 5, y + 19);
  }
  const result = frame.inferred ?
    `${(frame.inferenceMs / 1000).toFixed(2)}초 · ${frame.boxes.length ? `검출 ${frame.boxes.length}개` : '검출 없음'}` :
    frame.attempted ? '추론 실패' : '조기 종료로 미추론';
  caption.textContent = `${position} · ${result}`;
  figure.append(canvas, caption);
  return figure;
}

button.onclick = async () => {
  live = false;
  ++previewSession;
  clearTimeout(retryTimer);
  resume.hidden = true;
  button.disabled = true;
  fullSeries.disabled = true;
  preview.removeAttribute('src');
  preview.hidden = true;
  gallery.hidden = true;
  statusLine.textContent = 'ESP32에서 객체 인식 중…';
  try {
    const mode = fullSeries.checked ? 'all' : 'person';
    const response = await fetch('/detect?series=' + mode, {cache:'no-store'});
    if (!response.ok) throw new Error(await response.text());
    const {series, frames} = await readDetection(response);
    gallery.replaceChildren(...await Promise.all(frames.map(renderFrame)));
    gallery.hidden = false;
    if (series?.samples) {
      const personVerdict = series.personConfirmed ? '사람 있음' :
        series.personFrames >= 1 ? '사람 후보' : '사람 미검출';
      const bedVerdict = series.bedConfirmed ? '침대 있음' :
        series.bedFrames >= 1 ? '침대 후보' : '침대 미검출';
      const earlyText = series.earlyExit ? ' · 사람 기준 조기 종료' : '';
      const personPeak = Number.isFinite(series.peakPersonRaw) ?
        ` · 사람 원시 최고 점수 ${(series.peakPersonRaw * 100).toFixed(1)}%` : '';
      const faceText = series.faceFrames ? ` · 얼굴 보완 ${series.faceFrames}장` : '';
      statusLine.textContent = `${personVerdict} (${series.personFrames}/${series.samples})${faceText}${personPeak} · ${bedVerdict} (${series.bedFrames}/${series.samples})${earlyText} · ${series.samples}/${series.captured}장 추론 · 평균 ${(series.avgInferenceMs / 1000).toFixed(2)}초 · 총 ${(series.durationMs / 1000).toFixed(1)}초`;
    } else if (series) {
      statusLine.textContent = '촬영한 모든 장에서 추론에 실패했습니다';
    } else {
      statusLine.textContent = '객체 인식 결과';
    }
  } catch (error) {
    statusLine.textContent = '인식 실패 · ' + error.message;
  } finally {
    button.disabled = false;
    fullSeries.disabled = false;
    resume.hidden = false;
  }
};
</script></html>)HTML";
