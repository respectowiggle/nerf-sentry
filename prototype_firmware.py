import cv2
import numpy as np
import os
import time
from picamera2 import Picamera2
import RPi.GPIO as GPIO

# ─────────────────────────────────────────────────────────────
#  PIN CONFIGURATION
# ─────────────────────────────────────────────────────────────

MOTOR_IN1 = 17
MOTOR_IN2 = 27
MOTOR_ENA = 22

# L298N – Actuator (Output 2 / IN3 & IN4 + ENB)
ACT_IN3   = 23
ACT_IN4   = 24
ACT_ENB   = 25   # PWM pin for speed control

PWM_FREQ  = 1000  # Hz

# ─────────────────────────────────────────────────────────────
#  TRACKING CONFIGURATION
# ─────────────────────────────────────────────────────────────

TARGET_NAME          = "Kenneth"   # name of the person to track
CONFIDENCE_THRESHOLD = 100.0      # LBPH max distance (lower = stricter)
DEADZONE_PX          = 30        # pixels from centre before motor stops
SPEED_FAST           = 50        # % duty cycle when face is far from centre
SPEED_SLOW           = 20        # % duty cycle when face is close to centre
FAST_THRESHOLD_PX    = 100       # pixel offset before switching to fast speed
LOST_TIMEOUT_S       = 0       # seconds before motor stops after losing face
LOST_FRAME_THRESHOLD = 10        # frames without face before starting lost timer

# ─────────────────────────────────────────────────────────────
#  CAMERA CONFIGURATION
# ─────────────────────────────────────────────────────────────

FRAME_WIDTH  = 640
FRAME_HEIGHT = 480

# ─────────────────────────────────────────────────────────────
#  FACE RECOGNITION CONFIGURATION
# ─────────────────────────────────────────────────────────────

HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
TRAINING_DATA_DIR = "training_data"
MODEL_SAVE_PATH   = "face_model.yml"
IMG_SIZE          = (200, 200)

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
    speed     : 0-100 (PWM duty cycle %)
    Swap IN1/IN2 assignments if the motor turns the wrong way.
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

    else:  # stop
        GPIO.output(MOTOR_IN1, GPIO.LOW)
        GPIO.output(MOTOR_IN2, GPIO.LOW)
        motor_pwm.ChangeDutyCycle(0)

def actuator_set(direction: str):

    if direction == 'forward':
        GPIO.output(ACT_IN3, GPIO.HIGH)
        GPIO.output(ACT_IN4, GPIO.LOW)
        GPIO.output(ACT_ENB, GPIO.HIGH)
    elif direction == 'backward': 
        GPIO.output(ACT_IN3, GPIO.LOW)
        GPIO.output(ACT_IN4, GPIO.HIGH)
        GPIO.output(ACT_ENB, GPIO.HIGH)
    else:
        GPIO.output(ACT_IN3, GPIO.LOW)
        GPIO.output(ACT_IN4, GPIO.LOW)
        GPIO.output(ACT_ENB, GPIO.LOW)


def fire():
    actuator_set('off')
    actuator_set('forward')
    time.sleep(5)
    actuator_set('backward')
    time.sleep(5)
    actuator_set('off')

# ─────────────────────────────────────────────────────────────
#  FACE DETECTOR + RECOGNIZER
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
        print(f"  Loading '{person_name}' (label {label_id}) ...")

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

    print(f"  {len(faces)} sample(s) loaded across {len(label_map)} person(s).")
    return faces, labels, label_map


def load_or_train_recognizer(detector):
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    if os.path.exists(MODEL_SAVE_PATH):
        recognizer.read(MODEL_SAVE_PATH)
        print(f"Model loaded from '{MODEL_SAVE_PATH}'")
        label_map = {
            i: name
            for i, name in enumerate(sorted(os.listdir(TRAINING_DATA_DIR)))
            if os.path.isdir(os.path.join(TRAINING_DATA_DIR, name))
        }
    else:
        print("No saved model found — training now ...")
        faces, labels, label_map = prepare_training_data(detector)
        if not faces:
            raise RuntimeError("No training samples found. Cannot train.")
        recognizer.train(faces, np.array(labels))
        recognizer.save(MODEL_SAVE_PATH)
        print(f"Model saved to '{MODEL_SAVE_PATH}'")

    return recognizer, label_map

# ─────────────────────────────────────────────────────────────
#  FIND TARGET FACE IN FRAME
# ─────────────────────────────────────────────────────────────

def find_target_face(gray, detector, recognizer, label_map, target_name):
    """
    Returns (cx, cy, w, h, confidence) of the best match for
    target_name, or None if not found.
    cx/cy are the centre pixel coordinates of the face.
    """
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
    )

    best = None  # (confidence, cx, cy, w, h)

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
#  TRACKING STATE MACHINE
# ─────────────────────────────────────────────────────────────

class State:
    SEARCHING = "SEARCHING"   # target not found
    CENTERING = "CENTERING"   # target found, moving motor
    CENTERED  = "CENTERED"    # target is in deadzone
    LOST      = "LOST"        # target was found, now gone

# ─────────────────────────────────────────────────────────────
#  MAIN TRACKING LOOP
# ─────────────────────────────────────────────────────────────

def run_tracking():
    print("=" * 55)
    print(f"  Face tracking motor control  —  target: {TARGET_NAME}")
    print("=" * 55)

    # ── Load vision models ────────────────────────────────────
    detector              = load_detector()
    recognizer, label_map = load_or_train_recognizer(detector)

    if TARGET_NAME not in label_map.values():
        raise ValueError(
            f"Target '{TARGET_NAME}' not found in trained labels: "
            f"{list(label_map.values())}"
        )

    # ── Pi Camera setup ───────────────────────────────────────
    picam = Picamera2()
    picam.configure(picam.create_preview_configuration(
        main={"format": "RGB888", "size": (FRAME_WIDTH, FRAME_HEIGHT)}
    ))
    picam.start()
    time.sleep(2)  # let camera warm up
    print("Camera ready.")
    # ─────────────────────────────────────────────────────────

    state            = State.SEARCHING
    lost_frame_count = 0
    lost_start_ts    = None

    print("Tracking started. Press CTRL+C to quit.\n")

    try:
        while True:
            # ── Grab frame ────────────────────────────────────
            frame = picam.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            frame_cx = FRAME_WIDTH // 2   # horizontal centre of frame

            result = find_target_face(
                gray, detector, recognizer, label_map, TARGET_NAME
            )

            # ── Target found ──────────────────────────────────
            if result is not None:
                cx, cy, w, h, confidence = result
                offset = cx - frame_cx    # + = face right of centre
                                          # - = face left of centre
                abs_offset = abs(offset)

                lost_frame_count = 0
                lost_start_ts    = None

                if abs_offset <= DEADZONE_PX:
                    # Face is centred — stop motor
                    motor_set('stop', 0)
                    state = State.CENTERED
                    fire()

                else:
                    # Choose speed based on how far off-centre the face is
                    speed     = SPEED_FAST if abs_offset > FAST_THRESHOLD_PX else SPEED_SLOW
                    direction = 'right' if offset > 0 else 'left'
                    motor_set(direction, speed)
                    state = State.CENTERING

                print(
                    f"  [{state:<10}]  "
                    f"offset: {offset:+4d}px  "
                    f"confidence: {confidence:.1f}  "
                    f"motor: {direction if abs_offset > DEADZONE_PX else 'stop'}",
                    end="\r"
                )

            # ── Target not found ──────────────────────────────
            else:
                lost_frame_count += 1

                if lost_frame_count >= LOST_FRAME_THRESHOLD:
                    if lost_start_ts is None:
                        lost_start_ts = time.time()
                        state         = State.LOST
                        print(f"\n  Target lost — stopping motor in {LOST_TIMEOUT_S}s ...")

                    if time.time() - lost_start_ts >= LOST_TIMEOUT_S:
                        motor_set('stop', 0)
                        state = State.SEARCHING
                        print(f"\n  [{state}]  scanning for '{TARGET_NAME}' ...",
                              end="\r")

    except KeyboardInterrupt:
        print("\n\nStopped by user.")

    finally:
        motor_set('stop', 0)
        motor_pwm.stop()
        GPIO.cleanup()
        picam.stop()
        print("Motor stopped, GPIO cleaned up, camera released.")


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_tracking()