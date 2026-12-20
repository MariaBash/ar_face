"""AR-распознавание эмоций в реальном времени (локально).

MediaPipe находит лица -> CNN (PyTorch) классифицирует эмоцию -> OpenCV рисует
AR-оверлей: рамка, ключевые точки, подпись и полоски вероятностей.

Запуск:  python app.py                # веб-камера 0
         python app.py --source video.mp4
Клавиши: q — выход, m — зеркало, b — полоски вероятностей, k — ключевые точки
"""
import argparse
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import torch

from model import EmotionNet

# BGR-цвета для эмоций
COLORS = {
    "angry": (60, 60, 230), "disgust": (60, 160, 60), "fear": (200, 80, 160),
    "happy": (60, 200, 255), "neutral": (200, 200, 200),
    "sad": (230, 140, 60), "surprise": (0, 230, 230),
}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VideoStream:
    """Чтение кадров в отдельном потоке: всегда отдаём самый свежий кадр -> нет лага."""

    def __init__(self, source, width, height):
        self.cap = cv2.VideoCapture(source)
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.live = isinstance(source, int)
        self.ok, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.stopped = False
        if self.live:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, frame

    def read(self):
        if not self.live:
            return self.cap.read()
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def release(self):
        self.stopped = True
        self.cap.release()


class EmotionClassifier:
    def __init__(self, weights, device):
        ckpt = torch.load(weights, map_location=device)
        self.classes = ckpt["classes"]
        self.img = ckpt.get("img", 48)
        self.device = device
        self.net = EmotionNet(len(self.classes)).to(device)
        self.net.load_state_dict(ckpt["model"])
        self.net.eval()

    @torch.inference_mode()
    def predict(self, crops):
        """crops: список BGR-изображений лиц -> массив вероятностей [N, C]."""
        batch = []
        for c in crops:
            g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (self.img, self.img), interpolation=cv2.INTER_AREA)
            batch.append((g.astype(np.float32) / 255.0 - 0.5) / 0.5)
        x = torch.from_numpy(np.stack(batch))[:, None].to(self.device)
        return torch.softmax(self.net(x), dim=1).cpu().numpy()


class Track:
    """Простейший трекер лица: сглаживает вероятности (EMA), чтобы метка не мигала."""

    def __init__(self, center, n_classes):
        self.center = center
        self.probs = np.full(n_classes, 1.0 / n_classes, dtype=np.float32)
        self.missed = 0


def match_tracks(tracks, centers, max_dist):
    """Жадное сопоставление по расстоянию между центрами. Возвращает индекс трека для каждого лица."""
    assigned, used = [], set()
    for c in centers:
        best, best_d = None, max_dist
        for i, t in enumerate(tracks):
            d = np.hypot(c[0] - t.center[0], c[1] - t.center[1])
            if i not in used and d < best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
        assigned.append(best)
    return assigned


def draw_overlay(frame, box, kps, probs, classes, show_bars, show_kps):
    x, y, w, h = box
    k = int(np.argmax(probs))
    name, conf = classes[k], probs[k]
    color = COLORS.get(name, (255, 255, 255))

    # «уголки» вместо сплошной рамки — выглядит как AR-HUD
    L = max(12, w // 5)
    for (px, py, dx, dy) in [(x, y, 1, 1), (x + w, y, -1, 1),
                             (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(frame, (px, py), (px + dx * L, py), color, 3, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * L), color, 3, cv2.LINE_AA)

    if show_kps:
        for (kx, ky) in kps:
            cv2.circle(frame, (kx, ky), 3, color, -1, cv2.LINE_AA)

    label = f"{name} {conf*100:.0f}%"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    ty = max(y - 8, th + 8)
    cv2.rectangle(frame, (x, ty - th - 8), (x + tw + 10, ty + 4), color, -1)
    cv2.putText(frame, label, (x + 5, ty - 3), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (20, 20, 20), 2, cv2.LINE_AA)

    if show_bars:
        H, W = frame.shape[:2]
        bw, row = 110, 18
        bx = x + w + 10 if x + w + 10 + bw + 70 < W else max(x - bw - 80, 0)
        for i, (cn, p) in enumerate(zip(classes, probs)):
            by = y + i * row
            if by + row > H:
                break
            cv2.rectangle(frame, (bx, by), (bx + bw, by + 12), (50, 50, 50), -1)
            cv2.rectangle(frame, (bx, by), (bx + int(bw * p), by + 12),
                          COLORS.get(cn, (255, 255, 255)), -1)
            cv2.putText(frame, cn, (bx + bw + 6, by + 11), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/emotion_net.pt")
    ap.add_argument("--source", default="0", help="индекс камеры или путь к видео")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--ema", type=float, default=0.6, help="сглаживание (0..1, больше = плавнее)")
    ap.add_argument("--min-conf", type=float, default=0.5, help="порог уверенности детектора лиц")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    device = get_device()
    clf = EmotionClassifier(args.weights, device)
    print(f"Устройство: {device}, классы: {clf.classes}")

    detector = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=args.min_conf)  # 0 = быстрая модель для лиц ≤2 м

    stream = VideoStream(source, args.width, args.height)
    tracks, mirror, show_bars, show_kps = [], True, True, True
    fps, t_prev = 0.0, time.time()

    while True:
        ok, frame = stream.read()
        if not ok or frame is None:
            if not stream.live:
                break
            continue
        if mirror:
            frame = cv2.flip(frame, 1)
        H, W = frame.shape[:2]

        res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        faces = []
        for d in res.detections or []:
            bb = d.location_data.relative_bounding_box
            m = 0.1  # небольшой отступ вокруг лица
            x0 = int(max(0, (bb.xmin - m * bb.width) * W))
            y0 = int(max(0, (bb.ymin - m * bb.height) * H))
            x1 = int(min(W, (bb.xmin + (1 + m) * bb.width) * W))
            y1 = int(min(H, (bb.ymin + (1 + m) * bb.height) * H))
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            kps = [(int(k.x * W), int(k.y * H)) for k in d.location_data.relative_keypoints]
            faces.append(((x0, y0, x1 - x0, y1 - y0), kps))

        if faces:
            crops = [frame[y:y + h, x:x + w] for (x, y, w, h), _ in faces]
            probs = clf.predict(crops)  # один батч на все лица
            centers = [(x + w / 2, y + h / 2) for (x, y, w, h), _ in faces]
            assigned = match_tracks(tracks, centers, max_dist=0.25 * W)
            face_tracks, matched = [], set()
            for tid, c, p in zip(assigned, centers, probs):
                if tid is None:
                    t = Track(c, len(clf.classes))
                    t.probs = p.copy()
                    tracks.append(t)
                else:
                    t = tracks[tid]
                    t.probs = args.ema * t.probs + (1 - args.ema) * p
                t.center, t.missed = c, 0
                matched.add(id(t))
                face_tracks.append(t)
            for t in tracks:
                if id(t) not in matched:
                    t.missed += 1
            tracks = [t for t in tracks if t.missed < 10]
            for (box, kps), t in zip(faces, face_tracks):
                draw_overlay(frame, box, kps, t.probs, clf.classes, show_bars, show_kps)
        else:
            for t in tracks:
                t.missed += 1
            tracks = [t for t in tracks if t.missed < 10]

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cv2.putText(frame, f"FPS {fps:.0f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("Emotion AR", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            mirror = not mirror
        elif key == ord("b"):
            show_bars = not show_bars
        elif key == ord("k"):
            show_kps = not show_kps

    stream.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
