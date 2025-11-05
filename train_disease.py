# train_disease.py — Stage-2 per-crop disease classifier (MobileNetV2)
# Usage:
#   python train_disease.py dataset_clean/tomato_diseases
#   python train_disease.py dataset_clean/potato_diseases
#   python train_disease.py dataset_clean/pepper_diseases

import sys, json, numpy as np, tensorflow as tf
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

IMG_SIZE = (224, 224)
BATCH    = 32
EPOCHS_FROZEN   = 14
EPOCHS_FINETUNE = 10
SEED = 42

def main():
    if len(sys.argv) < 2:
        print("Usage: python train_disease.py <dataset_dir>")
        sys.exit(1)

    DATA_DIR = sys.argv[1]
    if not Path(DATA_DIR).exists():
        raise SystemExit(f"[ERROR] Missing folder: {DATA_DIR}")

    np.random.seed(SEED); tf.random.set_seed(SEED)
    K.set_image_data_format('channels_last')
    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)  # force RGB

    # ----- Data -----
    train_gen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.20,
        rotation_range=25, width_shift_range=0.20, height_shift_range=0.20,
        zoom_range=0.25, shear_range=0.15, horizontal_flip=True,
        brightness_range=[0.7, 1.3]
    )
    val_gen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.20
    )

    train_ds = train_gen.flow_from_directory(
        DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
        subset='training', seed=SEED
    )
    val_ds = val_gen.flow_from_directory(
        DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
        subset='validation', seed=SEED, shuffle=False
    )

    # class list (order must match training)
    inv = {v: k for k, v in train_ds.class_indices.items()}
    classes = [inv[i] for i in range(len(inv))]
    prefix = Path(DATA_DIR).name.split('_')[0]  # tomato_diseases -> "tomato"
    classes_out = f"{prefix}_classes.json"
    model_out   = f"{prefix}_model.h5"
    json.dump(classes, open(classes_out, "w"), indent=2)
    print("[INFO] Classes:", classes)

    # class weights (help tiny classes like Potato___healthy)
    cw = compute_class_weight('balanced', classes=np.unique(train_ds.classes), y=train_ds.classes)
    class_weight = {i: float(cw[i]) for i in range(len(cw))}
    print("[INFO] Class weights:", class_weight)

    # ----- Model -----
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base.trainable = False

    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.35)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.35)(x)
    y = Dense(train_ds.num_classes, activation='softmax')(x)
    model = Model(base.input, y)

    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    model.compile(optimizer=Adam(1e-4), loss=loss, metrics=['accuracy'])

    cbs = [
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_accuracy', patience=2, factor=0.5),
        ModelCheckpoint(model_out, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    print("\n[TRAIN] Warm-up (frozen base)")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FROZEN,
              class_weight=class_weight, callbacks=cbs, verbose=1)

    # fine-tune last ~20% of the backbone
    cut = int(len(base.layers) * 0.8)
    for l in base.layers[cut:]:
        l.trainable = True
    model.compile(optimizer=Adam(5e-5), loss=loss, metrics=['accuracy'])

    print("\n[TRAIN] Fine-tune (last 20%)")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINETUNE,
              class_weight=class_weight, callbacks=cbs, verbose=1)

    model.save(model_out)
    print(f"\n✅ Saved model -> {model_out}")
    print(f"✅ Saved classes -> {classes_out}")

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"[EVAL] {prefix}: val_acc={val_acc:.4f}  val_loss={val_loss:.4f}")

if __name__ == "__main__":
    main()