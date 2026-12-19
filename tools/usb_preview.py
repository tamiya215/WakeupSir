#!/usr/bin/env python3
"""Serve the WakeupSir USB camera on this Mac's loopback interface."""

import argparse
import base64
from binascii import Error as Base64Error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Event, Thread
from time import monotonic

import serial


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>WakeupSir USB 카메라</title>
<style>
body{font:1rem system-ui;margin:2rem auto;padding:0 1rem;max-width:80rem;color:#eee;background:#15191d}
header{display:flex;align-items:baseline;justify-content:space-between;gap:1rem}
h1{font-size:1.2rem}img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#080a0c}
</style>
<header><h1>WakeupSir USB 카메라</h1><p id="rate" role="status">640 × 480 · 프레임 대기 중</p></header>
<img src="/stream" alt="WakeupSir 실시간 영상">
<script>
const rate = document.querySelector('#rate');
async function updateRate() {
  try {
    const response = await fetch('/fps', {cache: 'no-store'});
    if (!response.ok) throw new Error(response.status);
    const fps = Number(await response.text());
    rate.textContent = '640 × 480 · ' + (fps ? 'USB 수신 ' + fps.toFixed(1) + ' fps' : '프레임 대기 중');
  } catch {
    rate.textContent = '연결 끊김';
  }
  setTimeout(updateRate, 1000);
}
updateRate();
</script></html>""".encode()


class Camera:
    def __init__(self):
        self.updated = Condition()
        self.stop = Event()
        self.frame = None
        self.sequence = 0
        self.fps = 0.0

    def read(self, port):
        start = monotonic()
        count = 0
        try:
            while not self.stop.is_set():
                jpeg = self.read_frame(port)
                now = monotonic()
                with self.updated:
                    if jpeg:
                        self.frame = jpeg
                        self.sequence += 1
                        count += 1
                        self.updated.notify_all()
                    if now - start >= 1:
                        self.fps = count / (now - start)
                        start = now
                        count = 0
        except (OSError, serial.SerialException) as error:
            print(f"USB camera disconnected: {error}", flush=True)
        finally:
            with self.updated:
                self.fps = 0.0
                self.stop.set()
                self.updated.notify_all()

    @staticmethod
    def read_frame(port):
        deadline = monotonic() + 5
        expected = 0
        chunks = []
        while monotonic() < deadline:
            line = port.read_until(size=128).strip()
            if line.startswith(b"WSJPEG "):
                size = line[7:]
                expected = int(size) if size.isdigit() and 4 <= int(size) <= 1024 * 1024 else 0
                chunks.clear()
            elif expected and line == b"WSEND":
                try:
                    data = base64.b64decode(b"".join(chunks), validate=True)
                except Base64Error:
                    return None
                if len(data) == expected and data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                    return data
                return None
            elif expected and line:
                if len(chunks) >= (expected + 47) // 48:
                    return None
                chunks.append(line)
        return None


class PreviewHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        camera = self.server.camera
        if self.path == "/":
            self.send_page("text/html; charset=utf-8", PAGE)
        elif self.path == "/fps":
            with camera.updated:
                fps = camera.fps
            self.send_page("text/plain", f"{fps:.1f}".encode())
        elif self.path == "/stream":
            self.stream(camera)
        else:
            self.send_error(404)

    def log_message(self, *_args):
        pass

    def send_page(self, content_type, body):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def stream(self, camera):
        self.connection.settimeout(5)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=wakeupsir-frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        sequence = 0
        try:
            while not camera.stop.is_set():
                with camera.updated:
                    ready = camera.updated.wait_for(
                        lambda: camera.stop.is_set() or camera.sequence != sequence, timeout=5
                    )
                    if not ready or camera.stop.is_set():
                        return
                    frame = camera.frame
                    sequence = camera.sequence
                header = f"--wakeupsir-frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n"
                self.wfile.write(header.encode())
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", help="ESP32 USB device, e.g. /dev/cu.usbmodem…")
    parser.add_argument("--port", default=8765, type=int, help="local HTTP port")
    args = parser.parse_args()

    port = serial.Serial(port=None, baudrate=115200, timeout=1, exclusive=True)
    port.port = args.device
    port.dtr = port.rts = False
    port.open()
    with port, ThreadingHTTPServer(("127.0.0.1", args.port), PreviewHandler) as server:
        server.camera = Camera()
        reader = Thread(target=server.camera.read, args=(port,), daemon=True)
        reader.start()
        print(f"WakeupSir USB preview: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.camera.stop.set()
            reader.join(timeout=6)


if __name__ == "__main__":
    main()
