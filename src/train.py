import os
import pickle
import dlib
import cv2

DATASET_PATH = "dataset"
ENCODINGS_PATH = "encodings/encodings.pkl"

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")
face_rec_model = dlib.face_recognition_model_v1(
    "models/dlib_face_recognition_resnet_model_v1.dat"
)

known_encodings = []
known_names = []

print("[INFO] Starting training...")

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)

    if not os.path.isdir(person_path):
        continue

    print(f"[INFO] Processing {person}")

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        image = cv2.imread(image_path)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        faces = detector(rgb)

        for face in faces:
            shape = predictor(rgb, face)
            encoding = face_rec_model.compute_face_descriptor(rgb, shape)

            known_encodings.append(list(encoding))
            known_names.append(person)

data = {
    "encodings": known_encodings,
    "names": known_names
}

os.makedirs("encodings", exist_ok=True)

with open(ENCODINGS_PATH, "wb") as f:
    pickle.dump(data, f)

print("[INFO] Training complete. Encodings saved.")
