"""Webcam trial & benchmarking script reusing the multi-core classroom monitor."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import time

import cv2

import python as mon


def webcam_reader_worker(cam_idx: int, width: int, height: int, frame_q: mp.Queue, stop_ev: mp.Event) -> None:
    """Read frames from local webcam as fast as possible into the bounded queue."""
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        mon.put_latest(frame_q, (-1, None))
        return

    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    fid = 0
    try:
        while not stop_ev.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            fid += 1
            mon.put_latest(frame_q, (fid, frame))
    finally:
        cap.release()
        frame_q.cancel_join_thread()


def run_benchmark(cam_idx: int, width: int, height: int, seconds: float, headless: bool) -> None:
    cpu_total = os.cpu_count() or 8
    pose_threads = max(2, min(3, cpu_total // max(mon.POSE_WORKERS + 1, 1)))

    stop_ev = mp.Event()
    stream_q: mp.Queue = mp.Queue(maxsize=1)
    face_in_q: mp.Queue = mp.Queue(maxsize=1)
    eye_in_q: mp.Queue = mp.Queue(maxsize=1)
    pose_in_q: mp.Queue = mp.Queue(maxsize=1)
    face_out_q: mp.Queue = mp.Queue(maxsize=1)
    eye_out_q: mp.Queue = mp.Queue(maxsize=1)
    pose_out_q: mp.Queue = mp.Queue(maxsize=2)

    workers = [
        mp.Process(target=webcam_reader_worker, args=(cam_idx, width, height, stream_q, stop_ev), daemon=True),
        mp.Process(target=mon.face_worker, args=(face_in_q, face_out_q, mon.YUNET_PATH, stop_ev), daemon=True),
        mp.Process(target=mon.eye_worker, args=(eye_in_q, eye_out_q, mon.PARSER_PATH, 4, stop_ev), daemon=True),
    ]
    for _ in range(mon.POSE_WORKERS):
        workers.append(
            mp.Process(target=mon.pose_worker, args=(pose_in_q, pose_out_q, mon.POSE_PATH, pose_threads, stop_ev), daemon=True)
        )
    for p in workers:
        p.start()

    monitor = mon.AttentionMonitor()
    latest_faces = []
    latest_eyes = []
    latest_eyes_ts = 0.0
    latest_poses = []
    last_pose_fid = -1
    face_updates = 0
    eye_updates = 0
    pose_updates = 0
    frames_shown = 0
    fps = 0.0
    fps_samples: list[float] = []

    t_start = None
    fps_t0 = None
    fps_count = 0
    last_log_t = 0.0

    try:
        while True:
            if t_start is not None and seconds > 0 and (time.perf_counter() - t_start) >= seconds:
                break
            try:
                fid, frame = stream_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if fid == -1 or frame is None:
                print(f"ERROR: Could not open webcam index {cam_idx}", flush=True)
                break

            if t_start is None:
                t_start = time.perf_counter()
                fps_t0 = t_start
                last_log_t = t_start

            mon.put_latest(face_in_q, (fid, frame))
            mon.put_latest(pose_in_q, (fid, frame))

            try:
                while True:
                    _, latest_faces = face_out_q.get_nowait()
                    face_updates += 1
                    if latest_faces:
                        mon.put_latest(eye_in_q, (fid, frame, latest_faces))
                    else:
                        latest_eyes = []
            except queue.Empty:
                pass

            try:
                while True:
                    _, latest_eyes = eye_out_q.get_nowait()
                    latest_eyes_ts = time.monotonic()
                    eye_updates += 1
            except queue.Empty:
                pass

            try:
                while True:
                    pfid, poses = pose_out_q.get_nowait()
                    if pfid >= last_pose_fid:
                        last_pose_fid = pfid
                        latest_poses = poses
                        pose_updates += 1
            except queue.Empty:
                pass

            now = time.monotonic()
            active_eyes = latest_eyes if (now - latest_eyes_ts) < 0.8 else []
            tracks = monitor.update(latest_faces, latest_poses, active_eyes, now)

            fps_count += 1
            dt = time.perf_counter() - fps_t0
            if dt >= 0.5:
                fps = fps_count / dt
                fps_samples.append(fps)
                fps_count = 0
                fps_t0 = time.perf_counter()

            out = mon.draw_skeleton_and_hud(frame, tracks, monitor.global_away_since, now, fps)
            cv2.putText(
                out,
                f"BENCH | Workers: {len(workers)} | Face: {face_updates} | Eye: {eye_updates} | Pose: {pose_updates}",
                (12, out.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 220, 255),
                1,
                cv2.LINE_AA,
            )
            frames_shown += 1

            now_perf = time.perf_counter()
            if now_perf - last_log_t >= 1.0:
                last_log_t = now_perf
                el = max(now_perf - t_start, 1e-6)
                if tracks:
                    p_states = ", ".join(
                        f"{'LOOKING_TOWARDS' if p[4] else 'LOOKING_AWAY'}({p[0].label_reason}:{p[6]:.1f}s)"
                        for p in tracks
                    )
                else:
                    ga = (now - monitor.global_away_since) if monitor.global_away_since else 0.0
                    p_states = f"NO_FACE({ga:.1f}s)"
                print(
                    f"[{el:5.1f}s] FPS:{fps:5.1f} | FaceHz:{face_updates/el:4.1f} | EyeHz:{eye_updates/el:4.1f} | PoseHz:{pose_updates/el:4.1f} | {p_states}",
                    flush=True,
                )

            if not headless:
                cv2.imshow("Webcam Attention & Pose Benchmark", out)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27) or cv2.getWindowProperty("Webcam Attention & Pose Benchmark", cv2.WND_PROP_VISIBLE) < 1:
                    break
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
        if not headless:
            cv2.destroyAllWindows()

    elapsed = max((time.perf_counter() - t_start) if t_start is not None else 0.0, 1e-6)
    avg_fps = frames_shown / elapsed
    face_hz = face_updates / elapsed
    pose_hz = pose_updates / elapsed
    min_fps = min(fps_samples) if fps_samples else avg_fps
    max_fps = max(fps_samples) if fps_samples else avg_fps

    print("=== Webcam Benchmark Summary ===")
    print(f"Duration       : {elapsed:.2f} s")
    print(f"Frames shown   : {frames_shown} ({avg_fps:.1f} FPS avg, min {min_fps:.1f}, max {max_fps:.1f})")
    print(f"Face inference : {face_updates} updates ({face_hz:.1f} Hz)")
    print(f"Eye parser     : {eye_updates} updates ({eye_updates / elapsed:.1f} Hz)")
    print(f"Pose inference : {pose_updates} updates ({pose_hz:.1f} Hz)")
    print(f"Worker procs   : {len(workers)} (1 webcam + 1 face + 1 eye-parser + {mon.POSE_WORKERS} pose)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam trial & FPS benchmark for MDP Classroom Monitor")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height (default: 720)")
    parser.add_argument("--seconds", type=float, default=0.0, help="Auto-stop after N seconds (0 = run until q/Esc)")
    parser.add_argument("--headless", action="store_true", help="Disable preview window during benchmark")
    args = parser.parse_args()

    run_benchmark(args.camera, args.width, args.height, args.seconds, args.headless)


if __name__ == "__main__":
    mp.freeze_support()
    main()
