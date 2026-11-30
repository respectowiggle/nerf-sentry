import cv2
import os
import time
import sys

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────

TRAINING_DATA_DIR    = "training_data"   # Root folder for all subjects
HAAR_CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

TARGET_IMG_COUNT     = 100              # How many face crops to save per session
IMG_SIZE             = (200, 200)       # Must match your recognizer training size
CAPTURE_INTERVAL_S   = 0.15            # Seconds between captures (avoid duplicates)

# Detection tuning
SCALE_FACTOR         = 1.1
MIN_NEIGHBORS        = 6
MIN_FACE_SIZE        = (80, 80)         # Ignore tiny/false detections

# ─────────────────────────────────────────────────────────────
#  COLOURS  (BGR)
# ─────────────────────────────────────────────────────────────

GREEN  = (0,   220,   0)
YELLOW = (0,   215, 255)
RED    = (0,     0, 220)
WHITE  = (255, 255, 255)
BLACK  = (0,     0,   0)
GRAY   = (160, 160, 160)

# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────

def load_detector():
    detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if detector.empty():
        raise IOError(f"Cannot load Haar cascade from:\n  {HAAR_CASCADE_PATH}")
    return detector


def make_save_dir(person_name: str) -> str:
    """Create training_data/<name>/ and return its path."""
    path = os.path.join(TRAINING_DATA_DIR, person_name)
    os.makedirs(path, exist_ok=True)
    return path


def existing_image_count(save_dir: str) -> int:
    """Count how many .jpg files already exist in the folder."""
    return sum(1 for f in os.listdir(save_dir) if f.lower().endswith(".jpg"))


def draw_progress_bar(frame, x, y, width, height,
                      progress, total, color):
    """Draw a filled progress bar with a border."""
    cv2.rectangle(frame, (x, y), (x + width, y + height), GRAY, 1)
    filled = int(width * (progress / max(total, 1)))
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + height), color, -1)
    pct = int(100 * progress / max(total, 1))
    cv2.putText(frame, f"{progress}/{total}  ({pct}%)",
                (x + width + 10, y + height - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)


def draw_hud(frame, person_name, saved, target,
             face_found, capturing, countdown,
             save_dir, faces):
    """Render all overlay graphics onto the frame."""

    h, w = frame.shape[:2]

    # ── Detected face boxes ───────────────────────────────────
    for i, (fx, fy, fw, fh) in enumerate(faces):
        color = GREEN if i == 0 else GRAY    # highlight first (largest) face
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), color, 2)

        if i == 0:
            # Corner tick-marks for a "targeting" look
            tick = 14
            thickness = 2
            # top-left
            cv2.line(frame, (fx, fy), (fx + tick, fy), GREEN, thickness)
            cv2.line(frame, (fx, fy), (fx, fy + tick), GREEN, thickness)
            # top-right
            cv2.line(frame, (fx + fw, fy), (fx + fw - tick, fy), GREEN, thickness)
            cv2.line(frame, (fx + fw, fy), (fx + fw, fy + tick), GREEN, thickness)
            # bottom-left
            cv2.line(frame, (fx, fy + fh), (fx + tick, fy + fh), GREEN, thickness)
            cv2.line(frame, (fx, fy + fh), (fx, fy + fh - tick), GREEN, thickness)
            # bottom-right
            cv2.line(frame, (fx + fw, fy + fh), (fx + fw - tick, fy + fh), GREEN, thickness)
            cv2.line(frame, (fx + fw, fy + fh), (fx + fw, fy + fh - tick), GREEN, thickness)

    # ── Top status bar background ─────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 105), (30, 30, 30), -1)
    cv2.line(frame, (0, 105), (w, 105), GRAY, 1)

    # ── Subject name ──────────────────────────────────────────
    cv2.putText(frame, f"Subject : {person_name}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)

    # ── Save directory ────────────────────────────────────────
    cv2.putText(frame, f"Saving to: {save_dir}",
                (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, GRAY, 1)

    # ── Progress bar ──────────────────────────────────────────
    bar_color = GREEN if saved >= target else YELLOW
    draw_progress_bar(frame, 10, 68, 300, 18, saved, target, bar_color)

    # ── Face-found indicator ──────────────────────────────────
    dot_color = GREEN if face_found else RED
    cv2.circle(frame, (w - 20, 20), 10, dot_color, -1)
    face_label = "Face detected" if face_found else "No face"
    cv2.putText(frame, face_label,
                (w - 130, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, dot_color, 1)

    # ── Capturing flash ───────────────────────────────────────
    if capturing:
        cv2.rectangle(frame, (0, 0), (w, h), GREEN, 4)
        cv2.putText(frame, "● CAPTURING",
                    (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)

    # ── Countdown overlay ─────────────────────────────────────
    if countdown > 0:
        msg = f"Starting in  {countdown} …"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
        cx = (w - tw) // 2
        cy = (h + th) // 2
        # Shadow
        cv2.putText(frame, msg, (cx + 2, cy + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, BLACK, 4)
        cv2.putText(frame, msg, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, YELLOW, 3)

    # ── Done banner ───────────────────────────────────────────
    if saved >= target:
        msg = "✓ CAPTURE COMPLETE"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        cx = (w - tw) // 2
        cy = h // 2
        cv2.rectangle(frame, (cx - 15, cy - th - 15),
                      (cx + tw + 15, cy + 15), BLACK, -1)
        cv2.rectangle(frame, (cx - 15, cy - th - 15),
                      (cx + tw + 15, cy + 15), GREEN, 2)
        cv2.putText(frame, msg, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, GREEN, 3)

    # ── Bottom hint bar ───────────────────────────────────────
    cv2.rectangle(frame, (0, h - 32), (w, h), (30, 30, 30), -1)
    hints = "  SPACE: pause/resume    C: clear saved    Q: quit"
    cv2.putText(frame, hints, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, GRAY, 1)

    return frame

# ─────────────────────────────────────────────────────────────
#  MAIN CAPTURE FUNCTION
# ─────────────────────────────────────────────────────────────

def capture_training_images(person_name: str,
                             target_count: int = TARGET_IMG_COUNT,
                             countdown_s: int  = 3):
    """
    Capture `target_count` face-crop images for `person_name`.

    Controls during capture:
      SPACE  — pause / resume
      C      — delete all saved images for this session and restart count
      Q      — quit early (keeps whatever was saved)
    """

    save_dir = make_save_dir(person_name)
    detector = load_detector()

    # Count any images already in the folder so we don't overwrite them
    start_index = existing_image_count(save_dir)
    saved       = 0
    total_in_folder = start_index

    print(f"\n{'='*55}")
    print(f"  Subject       : {person_name}")
    print(f"  Save folder   : {save_dir}")
    print(f"  Target images : {target_count}")
    print(f"  Existing imgs : {start_index}")
    print(f"{'='*55}\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Cannot open webcam (device 0).")

    # ── Countdown ─────────────────────────────────────────────
    print(f"Get ready — capturing in {countdown_s} second(s) …")

    countdown_start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        remaining = int(countdown_s - (time.time() - countdown_start)) + 1
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces   = detector.detectMultiScale(
            gray, scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_NEIGHBORS, minSize=MIN_FACE_SIZE
        )

        frame = draw_hud(frame, person_name, 0, target_count,
                         len(faces) > 0, False, remaining,
                         save_dir, faces)
        cv2.imshow("Training Image Capture", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            print("Quit during countdown.")
            return

        if time.time() - countdown_start >= countdown_s:
            break

    # ── Capture loop ──────────────────────────────────────────
    paused          = False
    last_capture_ts = 0.0

    print("Capturing … (SPACE=pause, C=clear, Q=quit)\n")

    while saved < target_count:
        ret, frame = cap.read()
        if not ret:
            print("⚠ Failed to grab frame.")
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Equalise histogram for better detection in varied lighting
        gray_eq = cv2.equalizeHist(gray)

        faces = detector.detectMultiScale(
            gray_eq, scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_NEIGHBORS, minSize=MIN_FACE_SIZE
        )

        # Sort faces largest-first so we always save the most prominent face
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

        capturing = False

        if len(faces) > 0 and not paused:
            now = time.time()
            if now - last_capture_ts >= CAPTURE_INTERVAL_S:
                x, y, w, h = faces[0]           # use the largest face

                face_roi = gray[y:y+h, x:x+w]   # crop from non-equalised gray
                face_roi = cv2.resize(face_roi, IMG_SIZE)

                filename = os.path.join(
                    save_dir,
                    f"{person_name}_{start_index + saved:04d}.jpg"
                )
                cv2.imwrite(filename, face_roi)

                saved          += 1
                total_in_folder += 1
                last_capture_ts = now
                capturing       = True

                # Console progress
                bar_len  = 30
                filled   = int(bar_len * saved / target_count)
                bar      = "█" * filled + "░" * (bar_len - filled)
                print(f"\r  [{bar}]  {saved}/{target_count}  saved → {filename}",
                      end="", flush=True)

        # ── Draw overlay ──────────────────────────────────────
        status_frame = draw_hud(
            frame, person_name, saved, target_count,
            len(faces) > 0, capturing, 0,
            save_dir, faces
        )

        # ── Paused banner ─────────────────────────────────────
        if paused:
            ph, pw = frame.shape[:2]
            msg = "⏸  PAUSED  —  SPACE to resume"
            (tw, th), _ = cv2.getTextSize(
                msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cx = (pw - tw) // 2
            cy = ph // 2
            cv2.rectangle(status_frame,
                          (cx - 12, cy - th - 12),
                          (cx + tw + 12, cy + 12),
                          BLACK, -1)
            cv2.rectangle(status_frame,
                          (cx - 12, cy - th - 12),
                          (cx + tw + 12, cy + 12),
                          YELLOW, 2)
            cv2.putText(status_frame, msg, (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, YELLOW, 2)

        cv2.imshow("Training Image Capture", status_frame)

        # ── Key handling ──────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print(f"\n\nQuit early — {saved} image(s) saved.")
            break

        elif key == ord(' '):
            paused = not paused
            print(f"\n{'⏸  Paused' if paused else '▶  Resumed'}")

        elif key == ord('c'):
            # Delete all images saved THIS session and reset counter
            deleted = 0
            for f in os.listdir(save_dir):
                if f.lower().endswith(".jpg"):
                    os.remove(os.path.join(save_dir, f))
                    deleted += 1
            print(f"\n🗑  Cleared {deleted} image(s) from {save_dir} — restarting count.")
            saved       = 0
            start_index = 0

    # ── Show final frame with done banner ─────────────────────
    if saved >= target_count:
        print(f"\n\n✔ Captured {saved} images for '{person_name}'.")
        for _ in range(60):             # hold done screen for ~2 s
            ret, frame = cap.read()
            if not ret:
                break
            frame = draw_hud(frame, person_name, saved, target_count,
                             False, False, 0, save_dir, [])
            cv2.imshow("Training Image Capture", frame)
            if cv2.waitKey(33) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'='*55}")
    print(f"  Session summary")
    print(f"  Subject   : {person_name}")
    print(f"  Saved     : {saved} new image(s)")
    print(f"  Folder    : {save_dir}  ({total_in_folder} total)")
    print(f"{'='*55}\n")

# ─────────────────────────────────────────────────────────────
#  MULTI-SUBJECT SESSION MANAGER
# ─────────────────────────────────────────────────────────────

def list_existing_subjects() -> list:
    """Return a sorted list of subject names already in training_data/."""
    if not os.path.exists(TRAINING_DATA_DIR):
        return []
    return sorted(
        d for d in os.listdir(TRAINING_DATA_DIR)
        if os.path.isdir(os.path.join(TRAINING_DATA_DIR, d))
    )


def print_subjects_table():
    subjects = list_existing_subjects()
    if not subjects:
        print("  (no subjects yet)")
        return
    print(f"\n  {'#':<4} {'Name':<20} {'Images':<8} {'Path'}")
    print(f"  {'─'*4} {'─'*20} {'─'*8} {'─'*30}")
    for i, name in enumerate(subjects):
        path  = os.path.join(TRAINING_DATA_DIR, name)
        count = existing_image_count(path)
        print(f"  {i+1:<4} {name:<20} {count:<8} {path}")
    print()


def main():
    print("=" * 55)
    print("   Training Image Capture Utility")
    print("=" * 55)

    while True:
        print("\nExisting subjects:")
        print_subjects_table()

        print("Options:")
        print("  1. Add a new subject")
        print("  2. Add more images to an existing subject")
        print("  3. Quit")
        print("-" * 55)

        choice = input("Select [1-3]: ").strip()

        # ── New subject ───────────────────────────────────────
        if choice == "1":
            name = input("Enter new subject name (no spaces, e.g. Alice): ").strip()
            if not name:
                print("⚠ Name cannot be empty.")
                continue

            if name in list_existing_subjects():
                overwrite = input(
                    f"⚠ '{name}' already exists. Add more images? [y/N]: "
                ).strip().lower()
                if overwrite != 'y':
                    continue

            n = input(f"Number of images to capture [{TARGET_IMG_COUNT}]: ").strip()
            count = int(n) if n.isdigit() and int(n) > 0 else TARGET_IMG_COUNT

            cd = input("Countdown seconds [3]: ").