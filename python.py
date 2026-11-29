""" this code has been meat proxyed from claude i dont know how this works
"""
import cv2
import numpy as np
import onnxruntime as ort
from collections import deque

YUNET_PATH = "face_detection_yunet_2023mar.onnx"
PARSER_PATH = "resnet34.onnx"      # or resnet18.onnx (faster, a bit less accurate)

SIZE = 512             # the parser's input size
FACE_SCALE = 1.8       # how much context around the detected box the parser sees
SHRINK = 0.9           # face oval = inscribed ellipse of the box, shrunk a bit
START_SCORE = 0.9      # confidence needed to count as a real face (raise if you get false faces)
CONFIRM_FRAMES = 5     # a face must reach START_SCORE this many times before it is shown
KEEP_SCORE = 0.3       # confidence needed to keep following a face already tracked
HOLD_FRAMES = 30       # keep measuring a face this many frames after the detector loses it
SMOOTH = 5             # average the result over this many frames
VISIBLE_MIN = 0.80     # below this fraction the face is flagged as covered
MIN_FEATURE = {"eyes": 0.05, "nose": 0.15, "mouth": 0.05}

# CelebAMask-HQ classes used by the parser (0 = background)
SKIN, L_BROW, R_BROW, L_EYE, R_EYE, EYE_G, L_EAR, R_EAR, EAR_R, NOSE, MOUTH, U_LIP, L_LIP, \
    NECK, NECK_L, CLOTH, HAIR, HAT = range(1, 19)


def lookup(*labels):
    table = np.zeros(19, bool)
    table[list(labels)] = True
    return table


FACE = lookup(SKIN, L_BROW, R_BROW, L_EYE, R_EYE, EYE_G, L_EAR, R_EAR, NOSE, MOUTH, U_LIP, L_LIP)
HAIR_ONLY = lookup(HAIR)
EYES, NOSE_ONLY, LIPS = lookup(L_EYE, R_EYE, EYE_G), lookup(NOSE), lookup(MOUTH, U_LIP, L_LIP)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Parser:
    def __init__(self, path):
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, crop):
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.input_name: x})[0]
        return out[0].argmax(0).astype(np.uint8)


def align(frame, box, lm):
    """Crop the face upright (eyes level) and scaled to SIZE x SIZE. Returns the crop and the 2x3 transform."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    left, right = sorted(lm[:2], key=lambda p: p[0])
    angle = np.clip(np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0])), -35, 35)
    scale = SIZE / (FACE_SCALE * max(w, h))
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[:, 2] += (SIZE / 2 - cx, SIZE / 2 - cy)
    return cv2.warpAffine(frame, M, (SIZE, SIZE)), M, scale


def analyze(frame, box, lm, parse):
    """Returns (visible fraction, list of hidden features, colour map in crop space, transform)."""
    crop, M, scale = align(frame, box, lm)
    labels = parse(crop)
    pts = lm @ M[:, :2].T + M[:, 2]
    w, h = box[2] * scale, box[3] * scale

    oval = np.zeros((SIZE, SIZE), np.uint8)
    cv2.ellipse(oval, (SIZE // 2, SIZE // 2), (int(w / 2 * SHRINK), int(h / 2 * SHRINK)), 0, 0, 360, 1, -1)
    oval = oval.astype(bool)
    visible = FACE[labels] & oval

    # a hand has no class of its own and is labelled as skin, so also check that each key feature
    # is really present where the detector says it should be; if not, that area counts as covered
    mouth_centre = (pts[3] + pts[4]) / 2
    mouth_radius = np.linalg.norm(pts[3] - pts[4]) * 0.6
    checks = [("eyes", pts[0], 0.1 * w, EYES), ("eyes", pts[1], 0.1 * w, EYES),
              ("nose", pts[2], 0.1 * w, NOSE_ONLY), ("mouth", mouth_centre, mouth_radius, LIPS)]
    hidden = []
    for name, centre, radius, group in checks:
        window = np.zeros((SIZE, SIZE), np.uint8)
        cv2.circle(window, (int(centre[0]), int(centre[1])), max(int(radius), 1), 1, -1)
        window = window.astype(bool)
        if (group[labels] & window).sum() < MIN_FEATURE[name] * window.sum():
            visible &= ~window
            if name not in hidden:
                hidden.append(name)

    counted = oval & ~HAIR_ONLY[labels]
    fraction = (visible & counted).sum() / max(counted.sum(), 1)

    colour = np.zeros((SIZE, SIZE, 3), np.uint8)
    colour[counted] = (0, 0, 255)
    colour[visible & counted] = (0, 255, 0)
    return fraction, hidden, colour, M


class Track:
    def __init__(self, box, lm):
        self.box, self.lm, self.missed, self.hits = box, lm, 0, 1
        self.history = deque(maxlen=SMOOTH)


def update_tracks(tracks, faces):
    detections = [(f[:4].astype(float), f[4:14].reshape(5, 2).astype(float), float(f[14]))
                  for f in (faces if faces is not None else [])]
    used = set()
    for t in tracks:
        centre = np.array([t.box[0] + t.box[2] / 2, t.box[1] + t.box[3] / 2])
        best, best_dist = None, 0.5 * max(t.box[2], t.box[3])
        for i, (b, _, score) in enumerate(detections):
            if i in used:
                continue
            dist = np.linalg.norm(np.array([b[0] + b[2] / 2, b[1] + b[3] / 2]) - centre)
            if dist < best_dist:
                best, best_dist = i, dist
        if best is None:
            t.missed += 1
        else:
            used.add(best)
            t.box, t.lm, t.missed = detections[best][0], detections[best][1], 0
            if detections[best][2] >= START_SCORE:
                t.hits += 1
    for i, (b, lm, score) in enumerate(detections):
        if i not in used and score >= START_SCORE:
            tracks.append(Track(b, lm))
    # a face that was never confirmed is dropped the moment the detector stops seeing it
    return [t for t in tracks if t.missed <= HOLD_FRAMES and (t.hits >= CONFIRM_FRAMES or t.missed == 0)]


def main():
    camera = cv2.VideoCapture(0)
    ok, frame = camera.read()
    height, width = frame.shape[:2]
    detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (width, height), KEEP_SCORE)
    parse = Parser(PARSER_PATH)
    tracks = []

    while True:
        ok, frame = camera.read()
        if not ok:
            break
        _, faces = detector.detect(frame)
        tracks = update_tracks(tracks, faces)

        tint = np.zeros_like(frame)
        labels = []
        for t in tracks:
            if t.hits < CONFIRM_FRAMES:
                continue
            fraction, hidden, colour, M = analyze(frame, t.box, t.lm, parse)
            t.history.append(fraction)
            tint |= cv2.warpAffine(colour, M, (width, height), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            labels.append((t, np.mean(t.history), hidden))

        shaded = cv2.addWeighted(frame, 0.55, tint, 0.45, 0)
        frame = np.where(tint.any(axis=2, keepdims=True), shaded, frame)

        for t, fraction, hidden in labels:
            x, y, w, h = map(int, t.box)
            color = (0, 255, 0) if fraction >= VISIBLE_MIN and not hidden else (255, 255, 255)
            text = f"{fraction * 100:.0f}% visible" + (" (lost)" if t.missed else "")
            if hidden:
                text += " | covered: " + ", ".join(hidden)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, max(y - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Face Visibility", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()