import cv2
import csv
import json
import os
from datetime import datetime

model = cv2.face.LBPHFaceRecognizer_create()
model.read("trainer.yml")

with open("names.json", "r") as file:
    names = json.load(file)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)
marked = set()
csv_file = "attendance.csv"

while True:
    ok, frame = camera.read()
    if not ok:
        print("Camera open aagala.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        label, confidence = model.predict(face)

        if confidence < 70 and str(label) in names:
            name = names[str(label)]
            color = (0, 255, 0)

            if name not in marked:
                new_file = not os.path.exists(csv_file)
                with open(csv_file, "a", newline="") as file:
                    writer = csv.writer(file)
                    if new_file:
                        writer.writerow(["Name", "Date", "Time"])
                    writer.writerow([
                        name,
                        datetime.now().strftime("%Y-%m-%d"),
                        datetime.now().strftime("%H:%M:%S")
                    ])
                marked.add(name)
                print("Attendance marked:", name)
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Attendance - Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Done. Attendance saved in attendance.csv")