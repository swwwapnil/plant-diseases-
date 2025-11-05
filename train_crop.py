# train_crop.py  — Stage-1 crop classifier using MobileNetV2 (stable)
import os, json, numpy as np, tensorflow as tf
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import backend as K
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ---------------- CONFIG ----------------
DATA_DIR = "dataset_clean/crop_cls_balanced"
IMG_SIZE = (224, 224)
BATCH    = 32
EPOCHS_FROZEN   = 10
EPOCHS_FINETUNE = 10
SEED = 42
MODEL_OUT = "crop_model.h5"
CLASSES_OUT = "crop_classes.json"
# ----------------------------------------

def main():
    np.random.seed(SEED); tf.random.set_seed(SEED)
    K.set_image_data_format('channels_last')
    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)  # RGB

    train_gen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.20,
        rotation_range=25, width_shift_range=0.20, height_shift_range=0.20,
        zoom_range=0.25, shear_range=0.15, horizontal_flip=True,
        brightness_range=[0.7, 1.3]
    )
    val_gen = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=0.20)

    train_ds = train_gen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
                                             subset='training', seed=SEED)
    val_ds   = val_gen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
                                           subset='validation', seed=SEED, shuffle=False)

    inv = {v:k for k,v in train_ds.class_indices.items()}
    classes = [inv[i] for i in range(len(inv))]
    json.dump(classes, open(CLASSES_OUT, "w"), indent=2)
    print("[INFO] Classes:", classes)

    cw = compute_class_weight('balanced', classes=np.unique(train_ds.classes), y=train_ds.classes)
    class_weight = {i: float(cw[i]) for i in range(len(cw))}
    print("[INFO] Class weights:", class_weight)

    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.30)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.30)(x)
    y = Dense(train_ds.num_classes, activation='softmax')(x)
    model = Model(base.input, y)

    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    model.compile(optimizer=Adam(1e-4), loss=loss, metrics=['accuracy'])

    cbs = [
        EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_accuracy', patience=2, factor=0.5),
        ModelCheckpoint(MODEL_OUT, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    print("\n[TRAIN] Warm-up (frozen base)")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FROZEN,
              class_weight=class_weight, callbacks=cbs, verbose=1)

    # fine-tune last ~20% of base
    cut = int(len(base.layers)*0.8)
    for l in base.layers[cut:]: l.trainable = True
    model.compile(optimizer=Adam(5e-5), loss=loss, metrics=['accuracy'])

    print("\n[TRAIN] Fine-tune (last 20%)")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINETUNE,
              class_weight=class_weight, callbacks=cbs, verbose=1)

    model.save(MODEL_OUT)
    print(f"\n✅ Saved model -> {MODEL_OUT}")
    print(f"✅ Saved classes -> {CLASSES_OUT}")
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"[EVAL] val_acc={val_acc:.4f}  val_loss={val_loss:.4f}")

if __name__ == "__main__":
    if not Path(DATA_DIR).exists():
        raise SystemExit(f"[ERROR] Missing folder: {DATA_DIR}")
    main()
