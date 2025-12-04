import face_recognition, pickle, os

dataset_dir = "dataset"
names, encodings = [], []

for person in os.listdir(dataset_dir):
    person_dir = os.path.join(dataset_dir, person)
    if not os.path.isdir(person_dir):
        continue

    for file in os.listdir(person_dir):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(person_dir, file)
            print(f"Processing {path}...")
            img = face_recognition.load_image_file(path)
            faces = face_recognition.face_encodings(img)
            if len(faces) > 0:
                names.append(person)
                encodings.append(faces[0])
                print(f"✅ Encoded {person} ({file})")
            else:
                print(f"⚠️ No face found in {file}")

# Save encodings
os.makedirs("data", exist_ok=True)
with open("data/names.pkl", "wb") as f:
    pickle.dump(names, f)
with open("data/faces_data.pkl", "wb") as f:
    pickle.dump(encodings, f)

print(f"\n✅ Saved {len(names)} encodings to /data folder")
