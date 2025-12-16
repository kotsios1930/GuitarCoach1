import cv2
import mediapipe as mp
from collections import deque, Counter

# -------------------- ΒΑΣΙΚΕΣ ΡΥΘΜΙΣΕΙΣ -------------------- #
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

MAX_FRETS = 5  # 1..MAX_FRETS

# ROI: Περιοχή ταστιέρας (ρυθμίζεται και με πλήκτρα)
FRET_X1, FRET_Y1 = 220, 130
FRET_X2, FRET_Y2 = 900, 500

# Μέγεθος virtual διαγράμματος (μπορείς να το αλλάζεις με +/-)
DIAG_W = 300
DIAG_H = 180

# Λεξικό συγχορδιών
CHORD_SHAPES = {
    "Am": [("B", 1), ("D", 2), ("G", 2)],
    "C":  [("B", 1), ("D", 2), ("A", 3)],
    "G":  [("A", 2), ("E_low", 3), ("e", 3)],
    "D":  [("e", 2), ("G", 2), ("B", 3)],
    "Em": [("A", 2), ("D", 2)],
    "E":  [("G", 1), ("A", 2), ("D", 2)],
    "A":  [("D", 2), ("G", 2), ("B", 2)],
}

SMOOTH_N = 12
# ----------------------------------------------------------- #

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# -------------------- MAPPING ROI -> (STRING, FRET) -------------------- #

def strings_top_to_bottom():
    # ✅ ΠΑΝΩ = low E, ΚΑΤΩ = ψιλή e
    return ["E_low", "A", "D", "G", "B", "e"]


def map_y_to_string(y: int):
    """Μετατρέπει y pixel σε όνομα χορδής, μέσα στο ROI."""
    order = strings_top_to_bottom()
    if y < FRET_Y1 or y > FRET_Y2:
        return None

    zone_h = (FRET_Y2 - FRET_Y1) / 6.0
    idx = int((y - FRET_Y1) / zone_h)
    idx = max(0, min(5, idx))
    return order[idx]


def map_x_to_fret(x: int):
    """Μετατρέπει x pixel σε τάστο 1..MAX_FRETS, μέσα στο ROI. Εκτός ROI -> 0."""
    if x < FRET_X1 or x > FRET_X2:
        return 0

    w = (FRET_X2 - FRET_X1)
    fret_w = w / float(MAX_FRETS)
    fret = int((x - FRET_X1) / fret_w) + 1
    return max(1, min(MAX_FRETS, fret))


# -------------------- DEBUG OVERLAY (ROI ZONES) -------------------- #

def draw_fretboard_zones(frame):
    cv2.rectangle(frame, (FRET_X1, FRET_Y1), (FRET_X2, FRET_Y2), (255, 255, 255), 2)

    for i in range(1, 6):
        y = int(FRET_Y1 + i * (FRET_Y2 - FRET_Y1) / 6.0)
        cv2.line(frame, (FRET_X1, y), (FRET_X2, y), (255, 255, 255), 1)

    for f in range(1, MAX_FRETS):
        x = int(FRET_X1 + f * (FRET_X2 - FRET_X1) / float(MAX_FRETS))
        cv2.line(frame, (x, FRET_Y1), (x, FRET_Y2), (200, 200, 200), 1)

    # labels strings (left)
    order = strings_top_to_bottom()
    for i, s in enumerate(order):
        y = int(FRET_Y1 + i * (FRET_Y2 - FRET_Y1) / 6.0 + 14)
        cv2.putText(frame, s, (FRET_X1 - 70, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


# -------------------- VIRTUAL TASTIERA (DIAGRAM) -------------------- #

def draw_fretboard(frame, x, y, width, height, frets):
    order = strings_top_to_bottom()
    string_gap = height // 5
    fret_gap = width // frets

    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 10, y - 40), (x + width + 10, y + height + 45), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    for i in range(6):
        y_pos = y + i * string_gap
        cv2.line(frame, (x, y_pos), (x + width, y_pos), (255, 255, 255), 1)

    for f in range(frets + 1):
        x_pos = x + f * fret_gap
        thickness = 2 if f == 0 else 1
        cv2.line(frame, (x_pos, y), (x_pos, y + height), (200, 200, 200), thickness)

    for i, s in enumerate(order):
        y_pos = y + i * string_gap + 5
        cv2.putText(frame, s, (x - 55, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    for f in range(1, frets + 1):
        x_pos = x + (f - 1) * fret_gap + 4
        cv2.putText(frame, str(f), (x_pos, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return order, string_gap, fret_gap


def draw_chord_diagram(frame, chord_name, x, y, user_positions=None):
    order, sg, fg = draw_fretboard(frame, x, y, DIAG_W, DIAG_H, MAX_FRETS)

    title = chord_name if chord_name else "-"
    cv2.putText(frame, f"Chord: {title}", (x, y - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    if not chord_name or chord_name not in CHORD_SHAPES:
        return

    target = CHORD_SHAPES[chord_name]
    target_set = set(target)
    user_set = set(user_positions) if user_positions else set()

    correct = (user_positions is not None) and (user_set == target_set)
    target_color = (0, 255, 0) if correct else (0, 255, 255)

    for string, fret in target:
        if string not in order or fret <= 0:
            continue
        idx = order.index(string)
        cx = x + int((fret - 0.5) * fg)
        cy = y + int(idx * sg)
        cv2.circle(frame, (cx, cy), 9, target_color, -1)
        cv2.circle(frame, (cx, cy), 9, (0, 0, 0), 1)

    if user_positions is not None:
        msg = "Correct!" if correct else "Adjust fingers..."
        msg_color = (0, 255, 0) if correct else (0, 0, 255)
        cv2.putText(frame, msg, (x, y + DIAG_H + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, msg_color, 2)


# -------------------- FINGER POSITIONS -------------------- #

def get_finger_positions(hand_landmarks, width, height):
    finger_tips_ids = [8, 12, 16, 20]
    positions = []

    for tip_id in finger_tips_ids:
        lm = hand_landmarks.landmark[tip_id]
        x_px = int(lm.x * width)
        y_px = int(lm.y * height)

        if not (FRET_X1 <= x_px <= FRET_X2 and FRET_Y1 <= y_px <= FRET_Y2):
            continue

        s = map_y_to_string(y_px)
        f = map_x_to_fret(x_px)

        if s and f > 0:
            positions.append((s, f))

    return list(set(positions))


def normalize_shape(shape):
    return sorted(shape)


def recognize_chord(finger_positions):
    if not finger_positions:
        return None
    current = normalize_shape(finger_positions)
    for name, shape in CHORD_SHAPES.items():
        if normalize_shape(shape) == current:
            return name
    return None


# -------------------- ROI + DIAGRAM CONTROL (HOTKEYS) -------------------- #

def clamp_roi():
    global FRET_X1, FRET_Y1, FRET_X2, FRET_Y2
    FRET_X1 = max(0, min(FRET_X1, FRAME_WIDTH - 20))
    FRET_Y1 = max(0, min(FRET_Y1, FRAME_HEIGHT - 20))
    FRET_X2 = max(FRET_X1 + 20, min(FRET_X2, FRAME_WIDTH))
    FRET_Y2 = max(FRET_Y1 + 20, min(FRET_Y2, FRAME_HEIGHT))


def clamp_diag():
    global DIAG_W, DIAG_H
    DIAG_W = max(180, min(DIAG_W, 520))
    DIAG_H = max(120, min(DIAG_H, 360))


def handle_keys(key):
    """
    ROI:
      - WASD: μετακίνηση ROI (όλο)
      - T/G: Y1 πάνω/κάτω (πάνω πλευρά)
      - F/H: X1 αριστερά/δεξιά (αριστερή πλευρά)
      - I/K: Y2 πάνω/κάτω (κάτω πλευρά)
      - J/L: X2 αριστερά/δεξιά (δεξιά πλευρά)
      - R: reset ROI default

    Diagram:
      - + / - : μεγέθυνση / σμίκρυνση virtual ταστιέρας
    """
    global FRET_X1, FRET_Y1, FRET_X2, FRET_Y2, DIAG_W, DIAG_H

    step = 6
    edge = 10

    # move ROI
    if key == ord('w'):
        FRET_Y1 -= step; FRET_Y2 -= step
    elif key == ord('s'):
        FRET_Y1 += step; FRET_Y2 += step
    elif key == ord('a'):
        FRET_X1 -= step; FRET_X2 -= step
    elif key == ord('d'):
        FRET_X1 += step; FRET_X2 += step

    # resize ROI (all four sides)
    elif key == ord('t'):
        FRET_Y1 -= edge
    elif key == ord('g'):
        FRET_Y1 += edge
    elif key == ord('f'):
        FRET_X1 -= edge
    elif key == ord('h'):
        FRET_X1 += edge
    elif key == ord('i'):
        FRET_Y2 -= edge
    elif key == ord('k'):
        FRET_Y2 += edge
    elif key == ord('j'):
        FRET_X2 -= edge
    elif key == ord('l'):
        FRET_X2 += edge

    # reset ROI
    elif key == ord('r'):
        FRET_X1, FRET_Y1 = 220, 130
        FRET_X2, FRET_Y2 = 900, 500

    # diagram scale
    elif key in (ord('+'), ord('=')):  # '=' είναι το + χωρίς shift σε πολλά πληκτρολόγια
        DIAG_W = int(DIAG_W * 1.08)
        DIAG_H = int(DIAG_H * 1.08)
    elif key in (ord('-'), ord('_')):
        DIAG_W = int(DIAG_W * 0.92)
        DIAG_H = int(DIAG_H * 0.92)

    clamp_roi()
    clamp_diag()


# -------------------- MAIN -------------------- #

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    recent = deque(maxlen=SMOOTH_N)

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)

            chord_name = None
            finger_positions = []

            if results.multi_hand_landmarks:
                for handLms in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                    finger_positions = get_finger_positions(handLms, w, h)
                    chord_name = recognize_chord(finger_positions)

            recent.append(chord_name)
            best = None
            c = Counter([x for x in recent if x is not None])
            if len(c):
                best = c.most_common(1)[0][0]

            draw_fretboard_zones(frame)

            # debug positions
            y_text = 70
            for s, f in sorted(finger_positions):
                cv2.putText(frame, f"{s}-{f}", (12, y_text),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                y_text += 24

            det = best if best else "-"
            cv2.putText(frame, f"Detected: {det}", (12, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # virtual diagram (πάνω δεξιά)
            draw_chord_diagram(frame, best, x=w - (DIAG_W + 25), y=80, user_positions=finger_positions)

            cv2.putText(frame,
                        "ROI Move: WASD | ROI Resize: T/G(Y1) F/H(X1) I/K(Y2) J/L(X2) | +/- diagram | R reset | Q quit",
                        (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            cv2.imshow("GuitarCoachLite", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key != 255:
                handle_keys(key)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
