import csv
import os
from datetime import datetime

DATASET_PATH = "dataset"
ATTENDANCE_FILE = "attendance/attendance.csv"

def mark_attendance(recognized_names):
    today_date = datetime.now().strftime("%Y-%m-%d")

    # Get all registered students from dataset folder
    all_students = [
        name for name in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, name))
    ]

    os.makedirs("attendance", exist_ok=True)

    file_exists = os.path.isfile(ATTENDANCE_FILE)

    with open(ATTENDANCE_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)

        # Write header if file does not exist
        if not file_exists:
            writer.writerow(["Date", "Roll_No", "Status"])

        for student in all_students:
            if student in recognized_names:
                writer.writerow([today_date, student, "Present"])
            else:
                writer.writerow([today_date, student, "Absent"])

    print(f"[INFO] Attendance marked for {today_date}")
