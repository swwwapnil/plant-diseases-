# app/app.py
import os, json, numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# TensorFlow / Keras (MobileNetV2)
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------- Settings ----------
IMG_SIZE = (224, 224)                 # must match training
CROP_MIN = 0.55                       # reject if crop prob below this
DISEASE_MIN = 0.50                    # reject if disease prob below this
ALLOWED_MIME = {"image/jpeg","image/png","image/webp"}

# Paths (models are in project root in your screenshot)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

PATHS = {
    "crop_model": os.path.join(ROOT, "crop_model.h5"),
    "crop_classes": os.path.join(ROOT, "crop_classes.json"),

    "tomato_model": os.path.join(ROOT, "tomato_model.h5"),
    "tomato_classes": os.path.join(ROOT, "tomato_classes.json"),

    "potato_model": os.path.join(ROOT, "potato_model.h5"),
    "potato_classes": os.path.join(ROOT, "potato_classes.json"),

    "pepper_model": os.path.join(ROOT, "pepper_model.h5"),
    "pepper_classes": os.path.join(ROOT, "pepper_classes.json"),
}

# ---------- App ----------
app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB
CORS(app)

# Improve GPU/CPU memory behavior (safe on CPU too)
try:
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
except Exception:
    pass

# ---------- Load models once ----------
def _read_json(p): 
    with open(p, "r", encoding="utf-8") as f: 
        return json.load(f)

def _load_model(p):
    if not os.path.exists(p):
        raise RuntimeError(f"Missing model: {p}")
    return load_model(p)

crop_model = _load_model(PATHS["crop_model"])
crop_classes = _read_json(PATHS["crop_classes"])

disease_models = {
    "Tomato": {
        "model": _load_model(PATHS["tomato_model"]),
        "classes": _read_json(PATHS["tomato_classes"])
    },
    "Potato": {
        "model": _load_model(PATHS["potato_model"]),
        "classes": _read_json(PATHS["potato_classes"])
    },
    "Pepper": {
        "model": _load_model(PATHS["pepper_model"]),
        "classes": _read_json(PATHS["pepper_classes"])
    }
}

# ---------- Helpers ----------
def prep_image(file_stream):
    img = Image.open(file_stream).convert("RGB").resize(IMG_SIZE)
    x = np.array(img, dtype=np.float32)
    x = preprocess_input(x)          # MobileNetV2 preprocess
    x = np.expand_dims(x, axis=0)
    return x

def topk(probs, labels, k=3):
    idx = np.argsort(probs)[-k:][::-1]
    return [{"label": labels[i], "p": float(probs[i])} for i in idx]

# ---------- Routes ----------
@app.get("/")
def home():
    return app.send_static_file("index.html")

@app.get("/predict")
def page_predict():
    return app.send_static_file("predict.html")

@app.get("/history")
def page_history():
    return app.send_static_file("history.html")

@app.get("/docs")
def page_docs():
    return app.send_static_file("docs.html")

@app.get("/about")
def page_about():
    return app.send_static_file("about.html")

@app.post("/api/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if f.mimetype not in ALLOWED_MIME:
        return jsonify({"error": "Unsupported file type"}), 400

    try:
        x = prep_image(f.stream)

        # Stage 1: crop
        crop_probs = crop_model.predict(x, verbose=0)[0]
        crop_idx = int(np.argmax(crop_probs))
        crop = crop_classes[crop_idx]
        crop_conf = float(crop_probs[crop_idx])

        if crop_conf < CROP_MIN:
            return jsonify({
                "stage": "crop",
                "predicted_label": "Uncertain crop",
                "confidence": crop_conf,
                "top3": topk(crop_probs, crop_classes, 3)
            }), 200

        # Stage 2: disease for that crop
        m = disease_models.get(crop)
        if not m:
            return jsonify({
                "crop": crop,
                "crop_confidence": crop_conf,
                "predicted_label": f"Unsupported crop: {crop}",
                "confidence": 0.0
            }), 200

        d_probs = m["model"].predict(x, verbose=0)[0]
        d_idx = int(np.argmax(d_probs))
        disease = m["classes"][d_idx]
        d_conf = float(d_probs[d_idx])

        # optional reject
        if d_conf < DISEASE_MIN:
            return jsonify({
                "crop": crop,
                "crop_confidence": crop_conf,
                "predicted_label": f"{crop} (uncertain disease)",
                "confidence": d_conf,
                "top3": topk(d_probs, m["classes"], 3)
            }), 200

        return jsonify({
            "crop": crop,
            "crop_confidence": crop_conf,
            "predicted_label": disease,
            "confidence": d_conf,
            "top3": topk(d_probs, m["classes"], 3),
            "crop_top3": topk(crop_probs, crop_classes, 3)
        }), 200

    except Exception as e:
        return jsonify({"error": f"Failed to process: {e}"}), 500

if __name__ == "__main__":
    # run on a different port if your older app uses :5000
    app.run(host="127.0.0.1", port=5001, debug=True)