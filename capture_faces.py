import cv2
import os

name = input("Student name: ").strip()
if not name:
    print("Name enter pannunga.")
    raise SystemExit

folder = os.path.join("dataset", name)
os.makedirs(folder, exist_ok=True)

camera = cv2.VideoCapture(0)
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

count = 0
print("Face-ai camera pakkam kaattunga. S = photo save, Q = stop.")

while True:
    ok, frame = camera.read()
    if not ok:
        print("Camera open aagala.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.putText(frame, f"Saved: {count}/20", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Face Attendance - S save, Q quit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s") and len(faces) > 0:
        x, y, w, h = faces[0]
        face = gray[y:y+h, x:x+w]
        count += 1
        cv2.imwrite(os.path.join(folder, f"{count}.jpg"), face)
        print(f"Photo saved: {count}/20")
        if count >= 20:
            break
    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print(f"Done. Photos saved in: {folder}")