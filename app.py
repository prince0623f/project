from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
from flask_cors import CORS
import os

app = Flask(__name__, static_folder='static', template_folder='templates')

CORS(app)

# Load model
MODEL_PATH = "veg_freshness_model.h5"
model = load_model(MODEL_PATH)

# Class names
CLASS_NAMES = ["Ripe", "Unripe", "Old", "Damaged"]

# Preprocessing function
def preprocess(image_path):
    img = load_img(image_path, target_size=(128, 128))
    img = img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file found"})

    file = request.files["file"]
    file_path = "temp.jpg"
    file.save(file_path)

    img = preprocess(file_path)
    prediction = model.predict(img)[0]
    index = np.argmax(prediction)
    confidence = float(prediction[index])

    return jsonify({
        "class": CLASS_NAMES[index],
        "confidence": round(confidence * 100, 2)
    })

# Run
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
