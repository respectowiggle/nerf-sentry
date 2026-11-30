import cv2
import numpy as np
import os
import time
import RPi.GPIO as GPIO

# ─────────────────────────────────────────────────────────────
#  PIN CONFIGURATION  (adjust to your wiring)
# ─────────────────────────────────────────────────────────────

MOTOR_IN1 = 17
MOTOR_IN2 = 27
MOTOR_ENA = 22       # PWM pin for speed control

PWM_FREQ  = 1000     # Hz

# ─────────────────────────────────────────────────────────────
#  TRACKING CONFIGURATION
# ─────────────────────────────────────────────────────────────

TARGET_NAME          = "Alice"        # Name of the person to track
CONFIDENCE_THRESHOLD = 80.0           # LBPH max distance (lower = stricter)

# Center deadzone: face centre must be within ±DEADZONE_PX of
# the frame centre before the motor stops.
DEADZONE_PX          = 30

# Motor duty-cycle speeds
SPEED_FAST           = 70             # % — face is far from centre
SPEED_SLOW           = 40             # % — face is close to centre
FAST_THRESHOLD_PX    = 100            # px offset before switching to FAST

# How long (s) to keep rotating when no face is detected before stopping
LOST_TIMEOUT_S       = 2.0

# How many consecutive "not found" frames before we start the lost timer
LOST_FRAME_THRESHOLD = 10

# Haar cascade + LBPH paths
HAAR_CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
TRAINING_DATA_DIR    = "training_data"
MODEL_SAVE_PATH      = "face_model.yml"
IMG_SIZE             = (200, 200)

# ─────────────────────────────────────────────────────────────
#  GPIO SETUP
# ─────────────────────────────────────────────────────────────

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

for pin in [MOTOR_IN1, MOTOR_IN2, MOTOR_ENA]:
    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, GPIO.LOW)

motor_pwm = GPIO.PWM(MOTOR_ENA, PWM_FREQ)
motor_pwm.start(0)

# ─────────────────────────────────────────────────────────────
#  MOTOR HELPERS
# ─────────────────────────────────────────────────────────────

def motor_set(direction: str, speed: int):
    """
    direction : 'left' | 'right' | 'stop'
    speed     : 0-100  (PWM duty cycle %)

    Map 'left'/'right' to your physical wiring; swap IN1/IN2
    assignments if the motor turns the wrong way.
    """
    speed = max(0, min(100, speed))

    if direction == 'right':
        GPIO.output(MOTOR_IN1, GPIO.HIGH)
        GPIO.output(MOTOR_IN2, GPIO.LOW)
        motor_pwm.ChangeDutyCycle(speed)

    elif direction == 'left':
        GPIO.output(MOTOR_IN1, GPIO.LOW)
        GPIO.output(MOTOR_IN2, GPIO.HIGH)
        motor_pwm.ChangeDutyCycle(speed)

    else:   # 'stop'
        GPIO.output(MOTOR_IN1, GPIO.LOW)
        GPIO.output(MOTOR_IN2, GPIO.LOW)
        motor_pwm.ChangeDutyCycle(0)

# ─────────────────────────────────────────────────────────────
#  FACE DETECTOR + RECOGNIZER LOADER
# ─────────────────────────────────────────────────────────────

def load_detector():
    detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if detector.empty():
        raise IOError(f"Cannot load Haar cascade from: {HAAR_CASCADE_PATH}")
    return detector


def prepare_training_data(detector):
    faces, labels, label_map = [], [], {}

    if not os.path.exists(TRAINING_DATA_DIR):
        raise FileNotFoundError(
            f"Training directory '{TRAINING_DATA_DIR}' not found."
        )

    for label_id, person_name in enumerate(sorted(os.listdir(TRAINING_DATA_DIR))):
        person_dir = os.path.join(TRAINING_DATA_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        label_map[label_id] = person_name
        print(f"  Loading '{person_name}' (label {label_id}) …")

        for img_file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            detected = detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
            )
            for (x, y, w, h) in detected:
                face_roi = cv2.resize(gray[y:y+h, x:x+w], IMG_SIZE)
                faces.append(face_roi)
                labels.append(label_id)

    print(f"✔ {len(faces)} sample(s) loaded across {len(label_map)} person(s).")
    return faces, labels, label_map


def load_or_train_recognizer(detector):
    """Load saved model; retrain if model file is missing."""
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    if os.path.exists(MODEL_SAVE_PATH):
        recognizer.read(MODEL_SAVE_PATH)
        print(f"✔ Model loaded from '{MODEL_SAVE_PATH}'")
        # Rebuild label_map from disk
        label_map = {
            i: name
            for i, name in enumerate(sorted(os.listdir(TRAINING_DATA_DIR)))
            if os.path.isdir(os.path.join(TRAINING_DATA_DIR, name))
        }
    else:
        print("No saved model found — training now …")
        faces, labels, label_map = prepare_training_data(detector)
        if not faces:
            raise RuntimeError("No training samples found. Cannot train.")
        recognizer.train(faces, np.array(labels))
        recognizer.save(MODEL_SAVE_PATH)
        print(f"✔ Model saved to '{MODEL_SAVE_PATH}'")

    return recognizer, label_map

# ─────────────────────────────────────────────────────────────
#  TRACKING STATE MACHINE
# ─────────────────────────────────────────────────────────────

class TrackingState:
    SEARCHING  = "SEARCHING"    # target not found, scanning slowly
    CENTERING  = "CENTERING"    # target found, driving motor to centre
    CENTERED   = "CENTERED"     # target is in deadzone, motor stopped
    LOST       = "LOST"         # target was visible, now gone

# ─────────────────────────────────────────────────────────────
#  UTILITY — pick the best matching face from a frame
# ─────────────────────────────────────────────────────────────

def find_target_face(gray, detector, recognizer, label_map, target_name):
    """
    Returns (cx, cy, w, h, confidence) of the highest-confidence
    detection that matches target_name, or None if not found.
    cx / cy are the face-centre pixel coordinates.
    """
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
    )

    best = None   # (confidence, cx, cy, w, h)

    for (x, y, w, h) in faces:
        face_roi = cv2.resize(gray[y:y+h, x:x+w], IMG_SIZE)
        label_id, confidence = recognizer.predict(face_roi)

        name = label_map.get(label_id, "Unknown")

        if name == target_name and confidence < CONFIDENCE_THRESHOLD:
            cx = x + w // 2
            cy = y + h // 2
            if best is None or confidence < best[0]:
                best = (confidence, cx, cy, w, h)

    if best:
        conf, cx, cy, w, h = best
        return cx, cy, w, h, conf

    return None


# ─────────────────────────────────────────────────────────────
#  DRAW HUD OVERLAY
# ─────────────────────────────────────────────────────────────

def draw_hud(frame, state, target_cx, target_cy, w, h,
             frame_cx, offset, motor_dir, motor_speed, confidence):
    """Draws bounding box, offset bar, and state info onto frame."""

    if target_cx is not None:
        x = target_cx - w // 2
        y = target_cy - h // 2

        # Bounding box — green if centered, yellow if tracking
        box_color = (0, 255, 0) if state == TrackingState.CENTERED else (0, 215, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

        # Name + confidence label
        label = f"{TARGET_NAME}  ({confidence:.1f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), box_color, -1)
        cv2.putText(frame, label, (x + 3, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)

        # Cross-hair at face centre
        cv2.drawMarker(frame, (target_cx, target_cy), box_color,
                       cv2.MARKER_CROSS, 20, 2)

    # Vertical centre line
    cv2.line(frame, (frame_cx, 0), (frame_cx, frame.shape[0]),
             (200, 200, 200), 1, cv2.LINE_AA)

    # Deadzone band
    cv2.rectangle(frame,
                  (frame_cx - DEADZONE_PX, 0),
                  (frame_cx + DEADZONE_PX, frame.shape[0]),
                  (200, 200, 200), 1)

    # State text
    state_color = {
        TrackingState.SEARCHING : (0,  165, 255),   # orange
        TrackingState.CENTERING : (0,  215, 255),   # yellow
        TrackingState.CENTERED  : (0,  255,   0),   # green
        TrackingState.LOST      : (0,    0, 220),   # red
    }.get(state, (255, 255, 255))

    cv2.putText(frame, f"State : {state}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)
    cv2.putText(frame, f"Offset: {offset:+d} px",
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.putText(frame, f"Motor : {motor_dir}  {motor_speed}%",
                (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.putText(frame, "Press  Q  to quit",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    return frame


# ─────────────────────────────────────────────────────────────
#  MAIN TRACKING LOOP
# ─────────────────────────────────────────────────────────────

def run_tracking():
    print("=" * 55)
    print(f"  Face-tracking motor control  —  target: {TARGET_NAME}")
    print("=" * 55)

    # ── Load vision models ────────────────────────────────────
    detector              = load_detector()
    recognizer, label_map = load_or_train_recognizer(detector)

    if TARGET_NAME not in label_map.values():
        raise ValueError(
            f"Target '{TARGET_NAME}' is not in the trained label map: "
            f"{list(label_map.values())}"
        )

    # ── Open webcam ───────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Cannot open webcam (device 0).")

    print("\n▶ Tracking started — press  Q  to quit.\n")

    # ── State variables ───────────────────────────────────────
    state            = TrackingState.SEARCHING
    lost_frame_count = 0
    lost_start_ts    = None

    # HUD info (updated each frame, used only for display)
    hud_target_cx    = None
    hud_target_cy    = None
    hud_w = hud_h    = 0
    hud_confidence   = 0.0
    hud_motor_dir    = "stop"
    hud_motor_speed  = 0
    hud_offset       = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠ Failed to grab frame.")
                break

            frame_h, frame_w = frame.shape[:2]
            frame_cx          = frame_w // 2        # horizontal centre of frame

            gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = find_target_face(gray, detector, recognizer,
                                      label_map, TARGET_NAME)

            # ── FOUND ─────────────────────────────────────────
            if result is not None:
                cx, cy, w, h, confidence = result
                offset = cx - frame_cx              # + = face is to the right
                                                    # - = face is to the left

                # Update HUD info
                hud_target_cx   = cx
                hud_target_cy   = cy
                hud_w           = w
                hud_h           = h
                hud_confidence  = confidence
                hud_offset      = offset

                # Reset "lost" counters
                lost_frame_count = 0
                lost_start_ts    = None

                # ── Decide motor command based on offset ──────
                abs_offset = abs(offset)

                if abs_offset <= DEADZONE_PX:
                    # ✅ Face is centred — stop the motor
                    motor_set('stop', 0)
                    state           = TrackingState.CENTERED
                    hud_motor_dir   = "stop"
                    hud_motor_speed = 0

                else:
                    # 🔄 Need to move — choose speed tier
                    speed = SPEED_FAST if abs_offset > FAST_THRESHOLD_PX else SPEED_SLOW

                    # Drive toward the face
                    # offset > 0  → face is RIGHT of centre → rotate RIGHT
                    # offset < 0  → face is LEFT  of centre → rotate LEFT
                    direction = 'right' if offset > 0 else 'left'

                    motor_set(direction, speed)
                    state           = TrackingState.CENTERING
                    hud_motor_dir   = direction
                    hud_motor_speed = speed

            # ── NOT FOUND ─────────────────────────────────────
            else:
                lost_frame_count += 1

                if lost_frame_count >= LOST_FRAME_THRESHOLD:
                    # Start lost timer on first entry into LOST
                    if lost_start_ts is None:
                        lost_start_ts  = time.time()
                        state          = TrackingState.LOST
                        print(f"[Tracker] Target '{TARGET_NAME}' lost — "
                              f"will stop motor in {LOST_TIMEOUT_S}s …")

                    # Stop motor after timeout expires
                    if time.time() - lost_start_ts >= LOST_TIMEOUT_S:
                        motor_set('stop', 0)
                        state           = TrackingState.SEARCHING
                        hud_motor_dir   = "stop"
                        hud_motor_speed = 0
                        hud_target_cx   = None   # clear box from HUD

                # Clear confidence text when lost
                hud_confidence = 0.0
                hud_offset     = 0

            # ── Draw HUD ──────────────────────────────────────
            frame = draw_hud(
                frame,
                state,
                hud_target_cx,
                hud_target_cy,
                hud_w,
                hud_h,
                frame_cx,
                hud_offset,
                hud_motor_dir,
                hud_motor_speed,
                hud_confidence,
            )

            cv2.imshow("Face Tracking Motor Control  |  Q to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("User requested quit.")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        # ── Safe shutdown ─────────────────────────────────────
        motor_set('stop', 0)
        motor_pwm.stop()
        GPIO.cleanup()
        cap.release()
        cv2.destroyAllWindows()
        print("✔ Motor stopped, GPIO cleaned up, camera released.")


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_tracking()