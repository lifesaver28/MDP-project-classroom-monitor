"""Classroom Attention & Shoulder/Neck Monitor (Multi-Core ESP32-CAM Client)."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import multiprocessing as mp
import os
import queue
import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import onnxruntime as ort
import requests

BASE_DIR = Path(__file__).resolve().parent
YUNET_PATH = str(BASE_DIR / "face_detection_yunet_2023mar.onnx")
POSE_PATH = str(BASE_DIR / "yolov8n-pose.onnx")
PARSER_PATH = str(BASE_DIR / "resnet18.onnx")

# Default ESP32-CAM stream URL (auto-discovers esp32cam.local / hotspot if unset).
ESP32_STREAM_URL = os.environ.get("ESP32_URL", "")

NOT_LOOKING_LIMIT_SEC = 15.0
AWAY_DISPLAY_DELAY_SEC = 0.25
POSE_INPUT_SIZE = 640
POSE_CONF_THRES = 0.40
POSE_IOU_THRES = 0.45
KP_CONF_THRES = 0.35
FACE_SCORE_THRES = 0.60
POSE_WORKERS = 2
PARSER_SIZE = 512
MIN_EYE_FRAC = 0.04
PARSER_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
PARSER_STD = np.array([0.229, 0.224, 0.225], np.float32)
EYE_CLASSES = (4, 5, 6)  # L_EYE, R_EYE, EYE_G (eyeglasses) in CelebAMask-HQ

# COCO keypoint indices used for shoulder + neck skeleton
KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR, KP_L_SHOULDER, KP_R_SHOULDER = range(7)


def _probe_esp_host(host: str, timeout: float = 0.4) -> str | None:
    try:
        r = requests.get(f"http://{host}/status", timeout=timeout)
        if r.status_code == 200 and any(k in r.text for k in ("ESP32-CAM", "Auto-recording", "SD missing")):
            return host
    except Exception:
        pass
    return None


def discover_esp32_url() -> str:
    """Auto-discover ESP32-CAM on Windows hotspot (192.168.137.x) or mDNS."""
    candidates: list[str] = []
    seen: set[str] = set()
    try:
        arp_out = subprocess.check_output(["arp", "-a"], text=True, timeout=2.0)
        for ip in re.findall(r"\b192\.168\.137\.(\d+)\b", arp_out):
            if ip not in ("1", "255"):
                addr = f"192.168.137.{ip}"
                if addr not in seen:
                    seen.add(addr)
                    candidates.append(addr)
    except Exception:
        pass

    for host in candidates:
        if _probe_esp_host(host, timeout=0.8):
            return f"http://{host}:81/stream"

    if _probe_esp_host("esp32cam.local", timeout=1.5):
        try:
            return f"http://{socket.gethostbyname('esp32cam.local')}:81/stream"
        except Exception:
            return "http://esp32cam.local:81/stream"

    # Scan full Windows Mobile Hotspot subnet (192.168.137.2..254)
    scan_list = [f"192.168.137.{i}" for i in range(2, 255) if f"192.168.137.{i}" not in seen]
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
        for host in pool.map(_probe_esp_host, scan_list):
            if host:
                return f"http://{host}:81/stream"

    return "http://esp32cam.local:81/stream"


def put_latest(q: mp.Queue, item) -> None:
    """Keep queue bounded to newest item to avoid frame lag."""
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


def iter_mjpeg_frames(url: str):
    """Stream raw JPEG frames from an HTTP MJPEG endpoint with low latency."""
    while True:
        try:
            with requests.get(url, stream=True, timeout=(4, 6)) as resp:
                resp.raise_for_status()
                buf = bytearray()
                for chunk in resp.iter_content(chunk_size=4096):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi == -1:
                            if len(buf) > 65536:
                                del buf[:-2]
                            break
                        eoi = buf.find(b"\xff\xd9", soi + 2)
                        if eoi == -1:
                            if soi > 0:
                                del buf[:soi]
                            break
                        jpg = bytes(buf[soi : eoi + 2])
                        del buf[: eoi + 2]
                        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            yield frame
        except Exception:
            time.sleep(1.0)


def stream_reader_worker(source: str, frame_q: mp.Queue, stop_ev: mp.Event) -> None:
    """Process 1: reads frames from ESP32-CAM HTTP stream (or video file for testing)."""
    fid = 0
    if source.startswith(("http://", "https://")):
        try:
            for frame in iter_mjpeg_frames(source):
                if stop_ev.is_set():
                    break
                fid += 1
                put_latest(frame_q, (fid, frame))
        finally:
            frame_q.cancel_join_thread()
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    delay = 1.0 / max(fps, 1.0)
    try:
        while not stop_ev.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            fid += 1
            put_latest(frame_q, (fid, frame))
            sleep_s = delay - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        cap.release()
        frame_q.cancel_join_thread()


def face_worker(in_q: mp.Queue, out_q: mp.Queue, yunet_path: str, stop_ev: mp.Event) -> None:
    """Process 2: YuNet face + 5-landmark detection."""
    detector = None
    cur_size = (0, 0)
    try:
        while not stop_ev.is_set():
            try:
                fid, frame = in_q.get(timeout=0.1)
            except queue.Empty:
                continue
            h, w = frame.shape[:2]
            if detector is None:
                detector = cv2.FaceDetectorYN.create(yunet_path, "", (w, h), FACE_SCORE_THRES, 0.3, 50)
                cur_size = (w, h)
            elif (w, h) != cur_size:
                detector.setInputSize((w, h))
                cur_size = (w, h)
            _, faces = detector.detect(frame)
            parsed = []
            if faces is not None and len(faces) > 0:
                for f in faces:
                    lm = f[4:14].reshape(5, 2).astype(np.float32)
                    parsed.append((f[:4].astype(np.float32), lm, float(f[14])))
            put_latest(out_q, (fid, parsed))
    finally:
        out_q.cancel_join_thread()


def eye_worker(in_q: mp.Queue, out_q: mp.Queue, parser_path: str, threads: int, stop_ev: mp.Event) -> None:
    """Process 3: ResNet18 face segmentation to verify real eyes are visible (not covered by hands)."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(parser_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    yy, xx = np.ogrid[:PARSER_SIZE, :PARSER_SIZE]

    try:
        while not stop_ev.is_set():
            try:
                fid, frame, faces = in_q.get(timeout=0.1)
            except queue.Empty:
                continue
            results = []
            for box, lm, _ in faces:
                x, y, w, h = box
                cx, cy = float(x + w * 0.5), float(y + h * 0.5)
                eye_l, eye_r = (lm[0], lm[1]) if lm[0][0] <= lm[1][0] else (lm[1], lm[0])
                angle = float(np.clip(math.degrees(math.atan2(float(eye_r[1] - eye_l[1]), max(float(eye_r[0] - eye_l[0]), 1.0))), -35.0, 35.0))
                scale = PARSER_SIZE / (1.8 * max(float(w), float(h), 1.0))
                M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
                M[:, 2] += (PARSER_SIZE * 0.5 - cx, PARSER_SIZE * 0.5 - cy)
                crop = cv2.warpAffine(frame, M, (PARSER_SIZE, PARSER_SIZE))

                blob = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                blob = np.ascontiguousarray(((blob - PARSER_MEAN) / PARSER_STD).transpose(2, 0, 1)[None])
                labels = sess.run(None, {in_name: blob})[0][0].argmax(0)

                pts = lm[:2] @ M[:, :2].T + M[:, 2]
                rad = max(int(0.10 * float(w) * scale), 6)
                eye_mask = np.isin(labels, EYE_CLASSES)
                vis_each = []
                for px, py in pts:
                    win = (xx - px) ** 2 + (yy - py) ** 2 <= rad ** 2
                    frac = float((eye_mask & win).sum()) / max(int(win.sum()), 1)
                    vis_each.append(frac >= MIN_EYE_FRAC)
                results.append((cx, cy, all(vis_each)))
            put_latest(out_q, (fid, results))
    finally:
        out_q.cancel_join_thread()


def letterbox(frame: np.ndarray, size: int = POSE_INPUT_SIZE):
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, scale, left, top


def pose_worker(in_q: mp.Queue, out_q: mp.Queue, pose_path: str, threads: int, stop_ev: mp.Event) -> None:
    """Process 3+: YOLOv8n-pose ONNX inference for head, neck, and shoulder keypoints."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(pose_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    while not stop_ev.is_set():
        try:
            fid, frame = in_q.get(timeout=0.1)
        except queue.Empty:
            continue
        padded, scale, pad_x, pad_y = letterbox(frame, POSE_INPUT_SIZE)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        pred = sess.run(None, {in_name: blob})[0][0].T  # (8400, 56)

        scores = pred[:, 4]
        mask = scores >= POSE_CONF_THRES
        pred = pred[mask]
        scores = scores[mask]

        poses = []
        if len(pred) > 0:
            cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, bw, bh], axis=1)
            keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), POSE_CONF_THRES, POSE_IOU_THRES)
            if len(keep) > 0:
                for idx in np.asarray(keep).reshape(-1):
                    bx, by, b_w, b_h = boxes[idx]
                    box = (
                        (bx - pad_x) / scale,
                        (by - pad_y) / scale,
                        b_w / scale,
                        b_h / scale,
                    )
                    kps = pred[idx, 5:].reshape(17, 3)[:7].copy()
                    kps[:, 0] = (kps[:, 0] - pad_x) / scale
                    kps[:, 1] = (kps[:, 1] - pad_y) / scale
                    poses.append((box, kps, float(scores[idx])))

        put_latest(out_q, (fid, poses))
    out_q.cancel_join_thread()


def is_looking_at_camera(lm: np.ndarray) -> tuple[bool, str]:
    """Estimate if face landmarks are oriented toward the camera."""
    eye_l, eye_r = (lm[0], lm[1]) if lm[0][0] <= lm[1][0] else (lm[1], lm[0])
    mouth_l, mouth_r = (lm[3], lm[4]) if lm[3][0] <= lm[4][0] else (lm[4], lm[3])
    nose = lm[2]

    eye_dx = float(eye_r[0] - eye_l[0])
    if eye_dx < 4.0:
        return False, "turned"

    roll = abs(math.degrees(math.atan2(float(eye_r[1] - eye_l[1]), eye_dx)))
    if roll > 40.0:
        return False, "tilted"

    eye_mid_x = 0.5 * float(eye_l[0] + eye_r[0])
    yaw_ratio = abs(float(nose[0]) - eye_mid_x) / eye_dx
    if yaw_ratio > 0.34:
        return False, "turned away"

    eye_y = 0.5 * float(eye_l[1] + eye_r[1])
    mouth_y = 0.5 * float(mouth_l[1] + mouth_r[1])
    face_v = mouth_y - eye_y
    if face_v < 4.0 or (face_v / eye_dx) < 0.42:
        return False, "looking down"

    pitch_ratio = (float(nose[1]) - eye_y) / face_v
    if pitch_ratio > 0.78:
        return False, "looking down"
    if pitch_ratio < 0.22:
        return False, "looking up"

    return True, "facing camera"


@dataclass
class PersonState:
    center: tuple[float, float]
    last_seen: float
    away_since: float | None = None
    last_looking_ts: float = 0.0
    base_neck: np.ndarray | None = None
    head_scale: float = 0.0
    smooth_l_sh: np.ndarray | None = None
    smooth_r_sh: np.ndarray | None = None
    smooth_neck: np.ndarray | None = None
    smooth_nose: np.ndarray | None = None
    smooth_move: float = 0.0
    tilt_deg: float = 0.0
    label_reason: str = "facing camera"
    eyes_visible: bool = True
    looking_streak: int = 0


def _ema_pt(prev: np.ndarray | None, cur: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return cur.copy() if prev is None else (1.0 - alpha) * prev + alpha * cur


def compute_neck_point(kps: np.ndarray, face, ps: PersonState) -> np.ndarray:
    """Estimate anatomical neck-base joint from head scale + shoulders so hunching/shrugging bends the angle."""
    l_sh, r_sh = kps[KP_L_SHOULDER][:2], kps[KP_R_SHOULDER][:2]
    sh_mid = (l_sh + r_sh) * 0.5
    sh_w = max(float(np.linalg.norm(r_sh - l_sh)), 1.0)

    head_pt = None
    raw_scale = 0.0
    l_ear, r_ear = kps[KP_L_EAR], kps[KP_R_EAR]
    l_eye, r_eye = kps[KP_L_EYE], kps[KP_R_EYE]
    nose = kps[KP_NOSE]

    if l_ear[2] >= KP_CONF_THRES and r_ear[2] >= KP_CONF_THRES:
        head_pt = (l_ear[:2] + r_ear[:2]) * 0.5
        raw_scale = float(np.linalg.norm(r_ear[:2] - l_ear[:2]))
    elif l_eye[2] >= KP_CONF_THRES and r_eye[2] >= KP_CONF_THRES:
        head_pt = (l_eye[:2] + r_eye[:2]) * 0.5
        raw_scale = float(np.linalg.norm(r_eye[:2] - l_eye[:2])) * 2.1
    elif face is not None:
        fx, fy, fw, fh = face[0]
        head_pt = np.array([fx + fw * 0.5, fy + fh * 0.52], dtype=np.float32)
        raw_scale = float(fw)
    elif nose[2] >= KP_CONF_THRES:
        head_pt = nose[:2]
        raw_scale = sh_w * 0.42

    if head_pt is None:
        return sh_mid

    if ps.head_scale <= 1.0:
        ps.head_scale = max(raw_scale, sh_w * 0.30)
    else:
        ps.head_scale = 0.85 * ps.head_scale + 0.15 * max(raw_scale, sh_w * 0.25)

    # Anchor neck base below head center along cervical axis (stays fixed when shoulders shrug up)
    neck_x = 0.35 * float(head_pt[0]) + 0.65 * float(sh_mid[0])
    neck_y = float(head_pt[1]) + 0.72 * ps.head_scale
    neck_y = max(float(head_pt[1]) + 0.35 * ps.head_scale, min(neck_y, float(sh_mid[1]) + 0.15 * sh_w))
    return np.array([neck_x, neck_y], dtype=np.float32)


class AttentionMonitor:
    def __init__(self) -> None:
        self.people: list[PersonState] = []
        self.global_away_since: float | None = None

    def update(self, faces, poses, eye_results, now: float):
        # Build person anchors from poses (preferred) or unmatched faces
        anchors = []
        used_faces = set()

        for box, kps, pscore in poses:
            l_sh, r_sh, nose = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER], kps[KP_NOSE]
            has_sh = l_sh[2] >= KP_CONF_THRES and r_sh[2] >= KP_CONF_THRES
            if has_sh:
                anchor = np.array([(l_sh[0] + r_sh[0]) * 0.5, (l_sh[1] + r_sh[1]) * 0.5], dtype=np.float32)
                ref_scale = max(float(np.linalg.norm(l_sh[:2] - r_sh[:2])), box[2] * 0.35, 40.0)
            else:
                anchor = np.array([box[0] + box[2] * 0.5, box[1] + box[3] * 0.3], dtype=np.float32)
                ref_scale = max(box[2] * 0.5, 40.0)

            best_fi, best_d = None, ref_scale * 1.4
            head_pt = nose[:2] if nose[2] >= KP_CONF_THRES else np.array([box[0] + box[2] * 0.5, box[1] + box[3] * 0.25])
            for fi, face_item in enumerate(faces):
                fbox, flm = face_item[0], face_item[1]
                if fi in used_faces:
                    continue
                fc = np.array([fbox[0] + fbox[2] * 0.5, fbox[1] + fbox[3] * 0.5])
                d = float(np.linalg.norm(fc - head_pt))
                in_box = (box[0] - 20 <= fc[0] <= box[0] + box[2] + 20) and (box[1] - 20 <= fc[1] <= box[1] + box[3] + 20)
                if in_box and d < best_d:
                    best_fi, best_d = fi, d

            face = None
            if best_fi is not None:
                used_faces.add(best_fi)
                face = faces[best_fi]
            anchors.append((tuple(anchor), box, kps if has_sh or nose[2] >= KP_CONF_THRES else None, face))

        for fi, face in enumerate(faces):
            if fi in used_faces:
                continue
            fbox = face[0]
            anchor = (float(fbox[0] + fbox[2] * 0.5), float(fbox[1] + fbox[3] * 0.5))
            anchors.append((anchor, fbox, None, face))

        matched_tracks = []
        used_people = set()
        for anchor, box, kps, face in anchors:
            best_pi, best_d = None, 140.0
            for pi, ps in enumerate(self.people):
                if pi in used_people:
                    continue
                d = math.hypot(anchor[0] - ps.center[0], anchor[1] - ps.center[1])
                if d < best_d:
                    best_pi, best_d = pi, d

            if best_pi is None:
                ps = PersonState(center=anchor, last_seen=now, last_looking_ts=now)
                self.people.append(ps)
                used_people.add(len(self.people) - 1)
            else:
                ps = self.people[best_pi]
                ps.center = anchor
                ps.last_seen = now
                used_people.add(best_pi)

            # Evaluate gaze / face orientation & eye visibility (ResNet18 segmentation)
            looking = False
            eyes_vis = False
            reason = "no face"
            if face is not None:
                fx, fy, fw, fh = face[0]
                fcx, fcy = float(fx + fw * 0.5), float(fy + fh * 0.5)
                eyes_vis = True
                if eye_results:
                    best_e, best_ed = None, max(float(fw), float(fh)) * 0.9
                    for ecx, ecy, evis in eye_results:
                        ed = math.hypot(ecx - fcx, ecy - fcy)
                        if ed < best_ed:
                            best_e, best_ed = evis, ed
                    if best_e is not None:
                        eyes_vis = best_e

                looking, reason = is_looking_at_camera(face[1])
                if looking and not eyes_vis:
                    looking, reason = False, "eyes covered"
            ps.eyes_visible = eyes_vis

            if looking:
                ps.looking_streak += 1
                ps.last_looking_ts = now
                if ps.looking_streak >= 2:
                    ps.away_since = None
            else:
                ps.looking_streak = 0
                if ps.away_since is None:
                    ps.away_since = now
            ps.label_reason = reason

            # Shoulder & neck kinematics
            if kps is not None:
                l_sh, r_sh, nose = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER], kps[KP_NOSE]
                if l_sh[2] >= KP_CONF_THRES and r_sh[2] >= KP_CONF_THRES:
                    raw_neck = compute_neck_point(kps, face, ps)
                    ps.smooth_l_sh = _ema_pt(ps.smooth_l_sh, l_sh[:2])
                    ps.smooth_r_sh = _ema_pt(ps.smooth_r_sh, r_sh[:2])
                    ps.smooth_neck = _ema_pt(ps.smooth_neck, raw_neck)
                    if nose[2] >= KP_CONF_THRES:
                        ps.smooth_nose = _ema_pt(ps.smooth_nose, nose[:2])

                    sh_w = max(float(np.linalg.norm(r_sh[:2] - l_sh[:2])), 1.0)
                    # Normalize tilt regardless of left/right ordering in camera view
                    left_pt, right_pt = (l_sh[:2], r_sh[:2]) if l_sh[0] <= r_sh[0] else (r_sh[:2], l_sh[:2])
                    ps.tilt_deg = math.degrees(math.atan2(float(right_pt[1] - left_pt[1]), max(float(right_pt[0] - left_pt[0]), 1.0)))
                    if ps.base_neck is None:
                        ps.base_neck = raw_neck.copy()
                    else:
                        disp = float(np.linalg.norm(raw_neck - ps.base_neck)) / sh_w
                        ps.smooth_move = 0.75 * ps.smooth_move + 0.25 * disp
                        ps.base_neck = 0.92 * ps.base_neck + 0.08 * raw_neck

            away_sec = (now - ps.away_since) if ps.away_since is not None else 0.0
            looking_now = away_sec < AWAY_DISPLAY_DELAY_SEC
            over_limit = away_sec > NOT_LOOKING_LIMIT_SEC
            matched_tracks.append((ps, box, kps, face, looking_now, over_limit, away_sec))

        self.people = [p for p in self.people if (now - p.last_seen) <= 3.0]

        if not matched_tracks:
            if self.global_away_since is None:
                self.global_away_since = now
        else:
            self.global_away_since = None

        return matched_tracks


def draw_skeleton_and_hud(frame: np.ndarray, tracks, global_away_since, now: float, fps: float) -> np.ndarray:
    any_away = False
    any_over_limit = False

    for ps, box, kps, face, looking_now, over_limit, away_sec in tracks:
        if not looking_now:
            any_away = True
        if over_limit:
            any_over_limit = True

        # Draw shoulder & neck skeleton (visual angle bends when hunching/shrugging)
        if ps.smooth_l_sh is not None and ps.smooth_r_sh is not None and ps.smooth_neck is not None:
            lp = (int(ps.smooth_l_sh[0]), int(ps.smooth_l_sh[1]))
            rp = (int(ps.smooth_r_sh[0]), int(ps.smooth_r_sh[1]))
            neck = (int(ps.smooth_neck[0]), int(ps.smooth_neck[1]))

            cv2.line(frame, lp, rp, (110, 130, 150), 1, cv2.LINE_AA)
            cv2.line(frame, lp, neck, (255, 220, 0), 3, cv2.LINE_AA)
            cv2.line(frame, neck, rp, (255, 220, 0), 3, cv2.LINE_AA)
            cv2.circle(frame, lp, 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, rp, 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, neck, 6, (0, 200, 255), -1, cv2.LINE_AA)

            if ps.smooth_nose is not None:
                np_pt = (int(ps.smooth_nose[0]), int(ps.smooth_nose[1]))
                cv2.line(frame, neck, np_pt, (0, 255, 200), 3, cv2.LINE_AA)
                cv2.circle(frame, np_pt, 5, (0, 255, 128), -1, cv2.LINE_AA)

        # Draw face box, eye visibility dots, and looking status
        if face is not None:
            x, y, w, h = map(int, face[0])
            eye_col = (0, 255, 0) if ps.eyes_visible else (0, 0, 255)
            for ept in (face[1][0], face[1][1]):
                cv2.circle(frame, (int(ept[0]), int(ept[1])), 3, eye_col, -1, cv2.LINE_AA)
        else:
            x, y, w, h = map(int, box)

        if looking_now:
            color = (0, 220, 0)
            status = "LOOKING TOWARDS CAMERA"
        elif not over_limit:
            color = (0, 180, 255)
            status = f"LOOKING AWAY ({ps.label_reason} {away_sec:.1f}s)"
        else:
            color = (0, 0, 255)
            status = f"LOOKING AWAY ({away_sec:.0f}s >15s)"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, status, (x, max(y - 10, 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2, cv2.LINE_AA)

    # Top summary bar
    if not tracks:
        g_away = (now - global_away_since) if global_away_since is not None else 0.0
        if g_away >= AWAY_DISPLAY_DELAY_SEC:
            banner = f"STATUS: LOOKING AWAY (no face {g_away:.1f}s)"
            bcol = (0, 0, 255) if g_away > NOT_LOOKING_LIMIT_SEC else (0, 180, 255)
        else:
            banner = "STATUS: CHECKING..."
            bcol = (0, 200, 255)
    elif any_over_limit:
        banner = "STATUS: LOOKING AWAY (>15s)"
        bcol = (0, 0, 255)
    elif any_away:
        banner = "STATUS: LOOKING AWAY"
        bcol = (0, 180, 255)
    else:
        banner = "STATUS: LOOKING TOWARDS CAMERA"
        bcol = (0, 220, 0)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (18, 18, 18), -1)
    cv2.putText(frame, banner, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bcol, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 125, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)
    return frame


def run_monitor(source: str, headless_seconds: float = 0.0) -> dict:
    cpu_total = os.cpu_count() or 8
    pose_threads = max(2, min(3, cpu_total // max(POSE_WORKERS + 1, 1)))

    stop_ev = mp.Event()
    stream_q: mp.Queue = mp.Queue(maxsize=1)
    face_in_q: mp.Queue = mp.Queue(maxsize=1)
    eye_in_q: mp.Queue = mp.Queue(maxsize=1)
    pose_in_q: mp.Queue = mp.Queue(maxsize=1)
    face_out_q: mp.Queue = mp.Queue(maxsize=1)
    eye_out_q: mp.Queue = mp.Queue(maxsize=1)
    pose_out_q: mp.Queue = mp.Queue(maxsize=2)

    workers = [
        mp.Process(target=stream_reader_worker, args=(source, stream_q, stop_ev), daemon=True),
        mp.Process(target=face_worker, args=(face_in_q, face_out_q, YUNET_PATH, stop_ev), daemon=True),
        mp.Process(target=eye_worker, args=(eye_in_q, eye_out_q, PARSER_PATH, 4, stop_ev), daemon=True),
    ]
    for _ in range(POSE_WORKERS):
        workers.append(
            mp.Process(target=pose_worker, args=(pose_in_q, pose_out_q, POSE_PATH, pose_threads, stop_ev), daemon=True)
        )
    for p in workers:
        p.start()

    monitor = AttentionMonitor()
    latest_faces = []
    latest_eyes = []
    latest_eyes_ts = 0.0
    latest_poses = []
    last_pose_fid = -1
    frames_shown = 0
    control_host = urlparse(source).hostname if source.startswith(("http://", "https://")) else None
    save_banner_msg = ""
    save_banner_until = 0.0
    save_state = ["", 0.0]
    t_start = time.perf_counter()
    fps_t0 = t_start
    fps_count = 0
    fps = 0.0

    try:
        while True:
            try:
                fid, frame = stream_q.get(timeout=0.05)
            except queue.Empty:
                if headless_seconds > 0 and (time.perf_counter() - t_start) >= headless_seconds:
                    break
                continue

            put_latest(face_in_q, (fid, frame))
            put_latest(pose_in_q, (fid, frame))

            try:
                while True:
                    _, latest_faces = face_out_q.get_nowait()
                    if latest_faces:
                        put_latest(eye_in_q, (fid, frame, latest_faces))
                    else:
                        latest_eyes = []
            except queue.Empty:
                pass

            try:
                while True:
                    _, latest_eyes = eye_out_q.get_nowait()
                    latest_eyes_ts = time.monotonic()
            except queue.Empty:
                pass

            try:
                while True:
                    pfid, poses = pose_out_q.get_nowait()
                    if pfid >= last_pose_fid:
                        last_pose_fid = pfid
                        latest_poses = poses
            except queue.Empty:
                pass

            now = time.monotonic()
            active_eyes = latest_eyes if (now - latest_eyes_ts) < 0.8 else []
            tracks = monitor.update(latest_faces, latest_poses, active_eyes, now)

            fps_count += 1
            dt = time.perf_counter() - fps_t0
            if dt >= 0.5:
                fps = fps_count / dt
                fps_count = 0
                fps_t0 = time.perf_counter()

            out = draw_skeleton_and_hud(frame, tracks, monitor.global_away_since, now, fps)
            if save_banner_msg and now < save_banner_until:
                cv2.putText(out, save_banner_msg, (12, out.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2, cv2.LINE_AA)
            frames_shown += 1

            if headless_seconds > 0:
                if (time.perf_counter() - t_start) >= headless_seconds:
                    break
            else:
                cv2.imshow("Classroom Attention & Shoulder Monitor", out)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty("Classroom Attention & Shoulder Monitor", cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("s") and control_host:
                    save_banner_msg = "Saving last 5 min on ESP32 SD..."
                    save_banner_until = now + 4.0
                    def _trigger_save(host: str):
                        try:
                            r = requests.get(f"http://{host}/save", timeout=3.0)
                            save_state[0] = r.text
                        except Exception as ex:
                            save_state[0] = f"Save failed: {ex}"
                        save_state[1] = time.monotonic() + 5.0
                    threading.Thread(target=_trigger_save, args=(control_host,), daemon=True).start()
            if save_state[0]:
                save_banner_msg, save_banner_until = save_state[0], save_state[1]
                save_state[0] = ""
    finally:
        stop_ev.set()
        for q in (stream_q, face_in_q, eye_in_q, pose_in_q, face_out_q, eye_out_q, pose_out_q):
            q.cancel_join_thread()
            q.close()
        for p in workers:
            p.join(timeout=1.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=0.5)
        if headless_seconds <= 0:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    return {"frames": frames_shown, "elapsed": elapsed, "fps": frames_shown / elapsed, "workers": len(workers)}


def main() -> None:
    parser = argparse.ArgumentParser(description="ESP32-CAM Multi-Core Attention & Shoulder Monitor")
    parser.add_argument("--url", "--source", dest="source", default=ESP32_STREAM_URL,
                        help="ESP32-CAM MJPEG stream URL (auto-discovers if omitted) or video file")
    parser.add_argument("--headless-sec", type=float, default=0.0,
                        help="Optional duration to run without GUI window (for benchmarking/testing)")
    args = parser.parse_args()

    source = args.source or discover_esp32_url()
    print(f"Using stream source: {source}", flush=True)
    stats = run_monitor(source, headless_seconds=args.headless_sec)
    if args.headless_sec > 0:
        print(f"Processed {stats['frames']} frames in {stats['elapsed']:.2f}s ({stats['fps']:.1f} FPS) across {stats['workers']} worker processes")


if __name__ == "__main__":
    mp.freeze_support()
    main()
