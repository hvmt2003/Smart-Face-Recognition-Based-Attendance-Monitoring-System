import pickle, numpy as np

names = pickle.load(open("data/names.pkl", "rb"))
faces = pickle.load(open("data/faces_data.pkl", "rb"))

print("Samples:", len(names))
print("Faces shape:", np.array(faces).shape)
print("Unique names:", set(names))
