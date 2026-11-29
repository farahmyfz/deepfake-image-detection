import io
import torch
from PIL import Image
from flask import Flask, render_template, request, jsonify
from transformers import ViTForImageClassification, ViTImageProcessor

app = Flask(__name__)

# Memuat model dan image processor yang sudah dilatih
MODEL_DIR = "./saved_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

processor = ViTImageProcessor.from_pretrained(MODEL_DIR)
model = ViTForImageClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Tidak ada file gambar yang dikirim."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong."}), 400

    try:
        # Baca dan konversi gambar ke RGB
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Preprocessing & inferensi model
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]

        predicted_class_idx = torch.argmax(probabilities).item()
        predicted_label = model.config.id2label[predicted_class_idx]
        confidence = round(probabilities[predicted_class_idx].item() * 100, 2)

        # Format pesan hasil sesuai label
        if predicted_label == "Fake":
            result_text = "AI Generated Image (Fake)"
        else:
            result_text = "Real Image"

        return jsonify({
            "prediction": result_text,
            "label": predicted_label,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": f"Gagal memproses gambar: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)