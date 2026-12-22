import os
import cv2
import json
import time
import threading
import webbrowser
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from src.rehab_session import RehabSession
from src.visual_guide import EXERCISE_GUIDES
from src.model_benchmark import evaluate_all_models, list_sample_files, predict_sample_file

VIDEOS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'videos'))
os.makedirs(VIDEOS_DIR, exist_ok=True)

class CameraManager:
    def __init__(self):
        self.session = RehabSession()
        self.lock = threading.Lock()
        self.running = False
        self.source = "webcam"
        self.video_file = ""
        self.paused = False
        self.video_progress = 0
        self.cap = None
        self.latest_jpeg = None
        self.thread = None
        self.benchmark_cache = None

    def make_placeholder_frame(self, title, subtitle):
        img = np.zeros((480, 720, 3), dtype=np.uint8)
        img[:] = (24, 30, 44)
        cv2.putText(img, title, (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (56, 189, 248), 2)
        cv2.putText(img, subtitle, (80, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (203, 213, 225), 1)
        ok, buf = cv2.imencode('.jpg', img)
        return buf.tobytes() if ok else b''

    def start_webcam(self):
        self.stop()
        with self.lock:
            self.session.reset_session()
        self.source = "webcam"
        self.paused = False
        self.video_progress = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def start_video(self, filename):
        filepath = os.path.join(VIDEOS_DIR, os.path.basename(filename))
        if not os.path.exists(filepath):
            return False
        self.stop()
        with self.lock:
            self.session.reset_session()
        self.source = "video"
        self.video_file = os.path.basename(filename)
        self.paused = False
        self.video_progress = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.latest_jpeg = self.make_placeholder_frame(
            "Yayin Durduruldu",
            "Canli kamerayi veya hazir video analizini baslatabilirsiniz"
        )

    def _resize_frame(self, frame, max_w=860):
        h, w = frame.shape[:2]
        if w > max_w:
            scale = max_w / float(w)
            frame = cv2.resize(frame, (max_w, int(h * scale)))
        return frame

    def _loop(self):
        if self.source == "video":
            filepath = os.path.join(VIDEOS_DIR, self.video_file)
            cap = cv2.VideoCapture(filepath)
        else:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            with self.lock:
                msg = "Video dosyasi acilamadi" if self.source == "video" else "Kamera bulunamadi"
                self.latest_jpeg = self.make_placeholder_frame(msg, "Lutfen baglantiyi veya dosya formatini kontrol edin")
            self.running = False
            return

        if self.source == "webcam":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            fps = 30.0
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 1.0 or fps > 120.0:
                fps = 25.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.source == "video" else 0
        frame_delay = 1.0 / fps
        self.cap = cap

        while self.running and cap.isOpened():
            if self.paused:
                time.sleep(0.05)
                continue

            t_start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                if self.source == "video":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    with self.lock:
                        self.session.finalize_partial_rep()
                    continue
                time.sleep(0.03)
                continue

            if self.source == "webcam":
                frame = cv2.flip(frame, 1)
            else:
                frame = self._resize_frame(frame)
                if total_frames > 0:
                    cur_f = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    self.video_progress = min(100, int((cur_f / total_frames) * 100))

            with self.lock:
                dt = frame_delay if self.source == "video" else None
                frame, _ = self.session.process_frame(frame, frame_dt=dt)

            ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                self.latest_jpeg = buf.tobytes()

            if self.source == "video":
                spent = time.perf_counter() - t_start
                if spent < frame_delay:
                    time.sleep(frame_delay - spent)
            else:
                time.sleep(0.005)

        cap.release()
        self.cap = None

    def get_frame_bytes(self):
        if self.latest_jpeg is None:
            return self.make_placeholder_frame(
                "PoseTherapy Hazir",
                "Kamera veya video akisi baslatiliyor..."
            )
        return self.latest_jpeg

    def list_videos(self):
        exts = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
        files = []
        if os.path.exists(VIDEOS_DIR):
            for name in sorted(os.listdir(VIDEOS_DIR)):
                if name.lower().endswith(exts):
                    files.append(name)
        return files

    def get_status(self):
        with self.lock:
            data = dict(self.session.current_status)
            summary = self.session.get_session_summary()
        data["camera_running"] = self.running
        data["source"] = self.source
        data["video_file"] = self.video_file
        data["paused"] = self.paused
        data["video_progress"] = self.video_progress
        data["videos"] = self.list_videos()
        data["exercises"] = list(self.session.method_map.keys())
        data["guides"] = EXERCISE_GUIDES
        data["avg_score"] = summary["avg_score"]
        data["recent_reps"] = summary["rep_history"][:4]
        return data

    def get_summary(self):
        with self.lock:
            return self.session.get_session_summary()

    def get_benchmark(self):
        if self.benchmark_cache is None:
            self.benchmark_cache = evaluate_all_models()
        return self.benchmark_cache

manager = CameraManager()

class PoseTherapyHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/':
            html_path = os.path.join(os.path.dirname(__file__), 'web', 'index.html')
            with open(html_path, 'rb') as f:
                content = f.read()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif parsed.path == '/video_feed':
            self.send_response(200)
            self.send_header('Age', '0')
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    frame_bytes = manager.get_frame_bytes()
                    self.wfile.write(b'--frame\r\n')
                    self.wfile.write(b'Content-Type: image/jpeg\r\n\r\n')
                    self.wfile.write(frame_bytes)
                    self.wfile.write(b'\r\n')
                    time.sleep(0.033)
            except Exception:
                return
        elif parsed.path == '/api/status':
            self.send_json(manager.get_status())
        elif parsed.path == '/api/summary':
            self.send_json(manager.get_summary())
        elif parsed.path == '/api/benchmark':
            self.send_json({"models": manager.get_benchmark()})
        elif parsed.path == '/api/files':
            self.send_json({"files": list_sample_files()})
        elif parsed.path == '/api/videos':
            self.send_json({"videos": manager.list_videos()})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/upload_video':
            qs = parse_qs(parsed.query)
            raw_name = qs.get('filename', ['uploaded_video.mp4'])[0]
            base_name = os.path.basename(raw_name).replace(' ', '_')
            safe_chars = [c for c in base_name if c.isalnum() or c in ('_', '-', '.')]
            safe_name = ''.join(safe_chars).strip('._')
            if not safe_name or '.' not in safe_name:
                safe_name = 'uploaded_video.mp4'
            length = int(self.headers.get('Content-Length', 0))
            if length <= 0:
                self.send_json({"ok": False, "error": "Bos dosya"}, status=400)
                return
            file_bytes = self.rfile.read(length)
            save_path = os.path.join(VIDEOS_DIR, safe_name)
            with open(save_path, 'wb') as f:
                f.write(file_bytes)
            manager.start_video(safe_name)
            self.send_json({"ok": True, "filename": safe_name, "videos": manager.list_videos()})
            return

        if parsed.path != '/api/control':
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get('Content-Length', 0))
        raw = self.rfile.read(length) if length > 0 else b'{}'
        data = json.loads(raw.decode('utf-8'))
        action = data.get('action')

        if action == 'start_camera':
            manager.start_webcam()
            self.send_json({"ok": True})
        elif action == 'stop_camera':
            manager.stop()
            self.send_json({"ok": True})
        elif action == 'start_video':
            ok = manager.start_video(data.get('filename', ''))
            self.send_json({"ok": ok})
        elif action == 'toggle_pause':
            if not manager.running:
                if manager.source == 'video' and manager.video_file:
                    manager.start_video(manager.video_file)
                else:
                    manager.start_webcam()
                manager.paused = False
            else:
                manager.paused = not manager.paused
            self.send_json({"ok": True, "paused": manager.paused, "running": manager.running})
        elif action == 'restart_video':
            if manager.source == 'video' and manager.video_file:
                manager.start_video(manager.video_file)
            self.send_json({"ok": True})
        elif action == 'set_mode':
            mode = data.get('mode', 'auto')
            ex = data.get('exercise')
            with manager.lock:
                manager.session.set_mode(mode, ex)
            self.send_json({"ok": True})
        elif action == 'reset_session':
            with manager.lock:
                manager.session.reset_session()
            self.send_json({"ok": True})
        elif action == 'predict_file':
            model_type = data.get('model', 'lstm')
            filename = data.get('file', '')
            try:
                res = predict_sample_file(model_type, filename)
                self.send_json({"ok": True, "result": res})
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
        else:
            self.send_json({"ok": False, "error": "Bilinmeyen islem"}, status=400)

def main():
    port = 8000
    server = ThreadingHTTPServer(('127.0.0.1', port), PoseTherapyHandler)
    manager.start_webcam()
    url = f"http://127.0.0.1:{port}"
    print(f"PoseTherapy Web Arayuzu calisiyor: {url}")
    print("Kapatmak icin Ctrl+C tuslayin.")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop()
        manager.session.close()
        server.server_close()

if __name__ == '__main__':
    main()
