import cv2
import os
import json
import numpy as np

faces = []
labels = []
names = {}

for label, name in enumerate(os.listdir("dataset")):
    folder = os.path.join("dataset", name)
    if not os.path.isdir(folder):
        continue

    names[str(label)] = name

    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            faces.append(cv2.resize(image, (200, 200)))
            labels.append(label)

if not faces:
    print("Dataset-la photos kidaikkala.")
    raise SystemExit

model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, np.array(labels))
model.save("trainer.yml")

with open("names.json", "w") as file:
    json.dump(names, file)

print(f"Training complete! {len(faces)} photos use panniyachu.")