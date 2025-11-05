# save_classes.py
import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# MUST match what you used in training
IMG_SIZE = (128, 128)      # ← change if you trained with a different size
BATCH = 32

gen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
train = gen.flow_from_directory(
    'dataset',
    target_size=IMG_SIZE,
    batch_size=BATCH,
    subset='training'
)

# Keras gives {class_name: index}; make a list in index order
inv = {v: k for k, v in train.class_indices.items()}
classes = [inv[i] for i in range(len(inv))]

with open('classes.json', 'w', encoding='utf-8') as f:
    json.dump(classes, f, ensure_ascii=False, indent=2)

print('Saved classes.json with', len(classes), 'classes:')
print(classes)
