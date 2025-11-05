# predict_cli.py
import sys, json, numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

IMG_SIZE = (128, 128)  # ← must match training and save_classes.py
MODEL_PATH = 'plant_model.h5'
CLASSES_PATH = 'classes.json'

model = load_model(MODEL_PATH)
classes = json.load(open(CLASSES_PATH, 'r', encoding='utf-8'))

def predict(path):
    img = Image.open(path).convert('RGB').resize(IMG_SIZE)
    x = np.array(img, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    probs = model.predict(x)[0]          # shape: (num_classes,)
    top = probs.argsort()[-3:][::-1]     # top-3
    return [(classes[i], float(probs[i])) for i in top]

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python predict_cli.py /path/to/leaf.jpg'); sys.exit(1)
    for label, p in predict(sys.argv[1]):
        print(f'{label:40s}  {p*100:6.2f}%')
