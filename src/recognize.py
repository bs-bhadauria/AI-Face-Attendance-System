import dlib
import cv2
import pickle
import numpy as np
import os
from datetime import datetime
import csv

# ==============================
# PATH CONFIG
# ==============================

ENCODINGS_PATH = "encodings/encodings.pkl"
PREDICTOR_PATH = "models/shape_predictor_68_face_landmarks.dat"
FACE_REC_MODEL_PATH = "models/dlib_face_recognition_resnet_model_v1.dat"
TEST_IMAGE_PATH = "group.jpg"
ATTENDANCE_FILE = "attendance/attendance.csv"
DATASET_PATH = "dataset"

# ==============================
# LOAD MODELS
# ==============================

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)
face_rec_model = dlib.face_recognition_model_v1(FACE_REC_MODEL_PATH)

# ==============================
# LOAD ENCODINGS
# ==============================

with open(ENCODINGS_PATH, "rb") as f:
    data = pickle.load(f)

known_encodings = np.array(data["encodings"])
known_names = data["names"]

# ==============================
# READ IMAGE
# ==============================

image = cv2.imread(TEST_IMAGE_PATH)

if image is None:
    print("❌ Image not found. Check file name.")
    exit()

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

faces = detector(rgb)

print(f"[INFO] Faces detected: {len(faces)}")

recognized_names = set()

# ==============================
# FACE LOOP
# ==============================

for face in faces:
    x1 = face.left()
    y1 = face.top()
    x2 = face.right()
    y2 = face.bottom()

    shape = predictor(rgb, face)
    encoding = face_rec_model.compute_face_descriptor(rgb, shape)
    encoding = np.array(encoding)

    distances = np.linalg.norm(known_encodings - encoding, axis=1)
    min_distance = np.min(distances)
    min_index = np.argmin(distances)

    if min_distance < 0.5:
        name = known_names[min_index]
        recognized_names.add(name)
    else:
        name = "Unknown"

    print(f"Match: {name} | Distance: {min_distance:.3f}")

    # Draw box
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Draw label
    cv2.putText(
        image,
        name,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

# ==============================
# SAVE OUTPUT IMAGE
# ==============================

OUTPUT_PATH = "output.jpg"
cv2.imwrite(OUTPUT_PATH, image)
print(f"[INFO] Output saved as {OUTPUT_PATH}")

# ==============================
# ATTENDANCE MARKING
# ==============================

today_date = datetime.now().strftime("%Y-%m-%d")

all_students = [
    name for name in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, name))
]

os.makedirs("attendance", exist_ok=True)

file_exists = os.path.isfile(ATTENDANCE_FILE)

with open(ATTENDANCE_FILE, mode="a", newline="") as file:
    writer = csv.writer(file)

    if not file_exists:
        writer.writerow(["Date", "Roll_No", "Status"])

    for student in all_students:
        if student in recognized_names:
            writer.writerow([today_date, student, "Present"])
        else:
            writer.writerow([today_date, student, "Absent"])

print(f"[INFO] Attendance marked for {today_date}")
