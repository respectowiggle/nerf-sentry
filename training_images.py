import cv2
import os
import time
from picamera2 import Picamera2

TRAINING_DATA_DIR = "training_data"
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE          = (200, 200)
CAPTURE_INTERVAL  = 0.15   # seconds between saves

def capture_training_images(person_name, num_images=100):
    save_dir = os.path.join(TRAINING_DATA_DIR, person_name)
    os.makedirs(save_dir, exist_ok=True)

    detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if detector.empty():
        raise IOError("Could not load Haar cascade.")

    picam = Picamera2()
    picam.configure(picam.create_preview_configuration(
        main={"format": "RGB888", "size": (640, 480)}
    ))
    picam.start()
    time.sleep(2)   # let the camera warm up

    count           = 0
    last_capture_ts = 0

    print(f"Capturing {num_images} images for '{person_name}'.")
    print("Press CTRL+C to quit early.\n")

    try:
        while count < num_images:
            frame = picam.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = detector.detectMultiScale(
                gray,
                scaleFactor  = 1.1,
                minNeighbors = 6,
                minSize      = (80, 80)
            )

            if len(faces) == 0:
                print("  No face detected - waiting...", end="\r")
                continue

            now = time.time()
            if (now - last_capture_ts) >= CAPTURE_INTERVAL:
                x, y, w, h   = faces[0]
                face_roi      = gray[y:y + h, x:x + w]
                face_roi      = cv2.resize(face_roi, IMG_SIZE)
                filename      = os.path.join(save_dir, f"{person_name}_{count:04d}.jpg")
                cv2.imwrite(filename, face_roi)
                last_capture_ts = now
                count          += 1

                # progress bar in terminal
                bar_len = 30
                filled  = int(bar_len * count / num_images)
                bar     = "█" * filled + "░" * (bar_len - filled)
                print(f"  [{bar}]  {count}/{num_images}", end="\r")

    except KeyboardInterrupt:
        print(f"\n\nStopped early.")

    picam.stop()
    print(f"\nDone. {count} images saved to '{save_dir}'.")


if __name__ == "__main__":
    name = input("Enter person's name: ").strip()
    n    = input("Number of images [100]: ").strip()
    num  = int(n) if n.isdigit() else 100
    capture_training_images(name, num)