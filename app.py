import os
import cv2
import dlib
import pickle
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from datetime import datetime
import csv

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/results"
ATTENDANCE_FILE = "attendance/attendance.csv"
DATASET_PATH = "dataset"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs("attendance", exist_ok=True)

# Load models
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")
face_rec_model = dlib.face_recognition_model_v1(
    "models/dlib_face_recognition_resnet_model_v1.dat"
)

# Load encodings
with open("encodings/encodings.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = np.array(data["encodings"])
known_names = data["names"]


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            result_path, recognized = process_image(filepath)

            mark_attendance(recognized)

            return render_template(
                "result.html",
                image_path=result_path,
                recognized=recognized,
            )

    return render_template("index.html")


def process_image(image_path):
    image = cv2.imread(image_path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    faces = detector(rgb)
    recognized_names = set()

    for face in faces:
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()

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

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            name,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    output_path = os.path.join(OUTPUT_FOLDER, "output.jpg")
    cv2.imwrite(output_path, image)

    return output_path, recognized_names


def mark_attendance(recognized_names):
    today_date = datetime.now().strftime("%Y-%m-%d")

    all_students = [
        name for name in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, name))
    ]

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


if __name__ == "__main__":
    app.run(debug=True)
