import cv2
import os
import numpy as np

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
TRAINING_DATA_DIR = "training_data"   # Folder: training_data/<person_name>/<images>
MODEL_SAVE_PATH   = "face_model.yml"
IMG_SIZE          = (200, 200)        # Resize all faces to this size

# ──────────────────────────────────────────────
# 1. LOAD THE FACE DETECTOR (Haar Cascade)
# ──────────────────────────────────────────────
def load_detector():
    detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if detector.empty():
        raise IOError(f"Cannot load Haar cascade from: {HAAR_CASCADE_PATH}")
    return detector


# ──────────────────────────────────────────────
# 2. PREPARE TRAINING DATA
#    Reads images from training_data/<name>/*.jpg
#    Returns (faces[], labels[], label_map{id: name})
# ──────────────────────────────────────────────
def prepare_training_data(detector):
    faces, labels, label_map = [], [], {}

    if not os.path.exists(TRAINING_DATA_DIR):
        raise FileNotFoundError(
            f"Training directory '{TRAINING_DATA_DIR}' not found.\n"
            "Create it and add sub-folders named after each person."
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
                print(f"    ⚠ Skipping unreadable file: {img_file}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            detected = detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
            )

            for (x, y, w, h) in detected:
                face_roi = gray[y : y + h, x : x + w]
                face_roi = cv2.resize(face_roi, IMG_SIZE)
                faces.append(face_roi)
                labels.append(label_id)

    print(f"\n✔ Loaded {len(faces)} face sample(s) across {len(label_map)} person(s).")
    return faces, labels, label_map


# ──────────────────────────────────────────────
# 3. TRAIN THE RECOGNIZER (LBPH)
# ──────────────────────────────────────────────
def train_recognizer(faces, labels):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_SAVE_PATH)
    print(f"✔ Model saved to '{MODEL_SAVE_PATH}'")
    return recognizer


# ──────────────────────────────────────────────
# 4. LOAD A PREVIOUSLY SAVED MODEL
# ──────────────────────────────────────────────
def load_recognizer():
    if not os.path.exists(MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"No saved model found at '{MODEL_SAVE_PATH}'. Train first."
        )
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_SAVE_PATH)
    print(f"✔ Model loaded from '{MODEL_SAVE_PATH}'")
    return recognizer


# ──────────────────────────────────────────────
# 5. REAL-TIME RECOGNITION via WEBCAM
# ──────────────────────────────────────────────
def run_recognition(recognizer, detector, label_map,
                    confidence_threshold=80.0):
    """
    confidence_threshold: LBPH distance — lower = more similar.
    Faces with distance > threshold are labelled 'Unknown'.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Cannot open webcam (device 0).")

    print("\n▶ Running live recognition — press  Q  to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠ Failed to grab frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            face_roi  = gray[y : y + h, x : x + w]
            face_roi  = cv2.resize(face_roi, IMG_SIZE)

            label_id, confidence = recognizer.predict(face_roi)

            if confidence < confidence_threshold:
                name  = label_map.get(label_id, "Unknown")
                color = (0, 200, 0)                          # green
                text  = f"{name}  ({confidence:.1f})"
            else:
                name  = "Unknown"
                color = (0, 0, 220)                          # red
                text  = f"Unknown  ({confidence:.1f})"

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Draw label background
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
            cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)

            # Draw label text
            cv2.putText(
                frame, text, (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1
            )

        cv2.imshow("Face Recognition  |  press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✔ Camera released. Goodbye!")


# ──────────────────────────────────────────────
# 6. CAPTURE TRAINING IMAGES FROM WEBCAM
#    Quick helper to build your own dataset
# ──────────────────────────────────────────────
def capture_training_images(person_name, num_images=50):
    save_dir = os.path.join(TRAINING_DATA_DIR, person_name)
    os.makedirs(save_dir, exist_ok=True)

    cap      = cv2.VideoCapture(0)
    detector = load_detector()
    count    = 0

    print(f"\n📸 Capturing {num_images} images for '{person_name}' — press  Q  to stop early.\n")

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            face_roi = gray[y : y + h, x : x + w]
            filename = os.path.join(save_dir, f"{person_name}_{count:03d}.jpg")
            cv2.imwrite(filename, face_roi)
            count += 1

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame, f"Captured: {count}/{num_images}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

        cv2.imshow("Capture Training Images  |  press Q to stop", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✔ Saved {count} image(s) to '{save_dir}'")


# ──────────────────────────────────────────────
# MAIN — simple CLI menu
# ──────────────────────────────────────────────
def main():
    print("=" * 50)
    print("   OpenCV Facial Recognition System")
    print("=" * 50)
    print("1. Capture training images from webcam")
    print("2. Train model from existing images")
    print("3. Run live recognition")
    print("4. Train + immediately run recognition")
    print("=" * 50)

    choice = input("Select an option [1-4]: ").strip()

    if choice == "1":
        name = input("Enter person's name: ").strip()
        n    = input("Number of images to capture [50]: ").strip()
        capture_training_images(name, int(n) if n.isdigit() else 50)

    elif choice == "2":
        detector = load_detector()
        print("\nScanning training data ...")
        faces, labels, label_map = prepare_training_data(detector)
        if not faces:
            print("❌ No face samples found. Add images to the training_data folder.")
            return
        train_recognizer(faces, labels)
        print(f"\nLabel map: {label_map}")

    elif choice == "3":
        detector   = load_detector()
        recognizer = load_recognizer()

        # Rebuild label_map from training data directory
        label_map = {
            i: name
            for i, name in enumerate(sorted(os.listdir(TRAINING_DATA_DIR)))
            if os.path.isdir(os.path.join(TRAINING_DATA_DIR, name))
        }
        run_recognition(recognizer, detector, label_map)

    elif choice == "4":
        detector = load_detector()
        print("\nScanning training data ...")
        faces, labels, label_map = prepare_training_data(detector)
        if not faces:
            print("❌ No face samples found.")
            return
        recognizer = train_recognizer(faces, labels)
        run_recognition(recognizer, detector, label_map)

    else:
        print("❌ Invalid option.")


if __name__ == "__main__":
    main()