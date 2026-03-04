import pickle
import os

files = ["model.pkl", "vectorizer.pkl"]
for f in files:
    if os.path.exists(f):
        print(f"Checking {f}...")
        try:
            with open(f, "rb") as file:
                data = pickle.load(file)
            print(f"Successfully loaded {f}. Type: {type(data)}")
        except Exception as e:
            print(f"Failed to load {f}: {e}")
    else:
        print(f"{f} does not exist!")
