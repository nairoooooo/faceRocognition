import cv2
import os
import numpy as np
from pathlib import Path

# Create recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

dataset_path = "dataset"
faces = []
labels = []

# Loop through each user folder
for user_id_folder in os.listdir(dataset_path):
    user_folder = os.path.join(dataset_path, user_id_folder)
    if not os.path.isdir(user_folder):
        continue

    # Loop through each image
    for image_name in os.listdir(user_folder):
        image_path = os.path.join(user_folder, image_name)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        faces.append(img)
        labels.append(int(user_id_folder))  # folder name = user_id

faces = np.array(faces)
labels = np.array(labels)

# Train recognizer
recognizer.train(faces, labels)

# Save the trained model
Path("model").mkdir(exist_ok=True)
recognizer.save("model/face_model.yml")

print("Training completed. Model saved in 'model/face_model.yml'")