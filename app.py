import gc
import hashlib
import hmac
import io
import os
import time
import torch
from PIL import Image
from flask import Flask, render_template, request, jsonify
from transformers import ViTForImageClassification, ViTImageProcessor

app = Flask(__name__)

# Batasi ukuran maksimal upload (5 MB) untuk mitigasi DoS / memory exhaustion
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Kunci rahasia server untuk HMAC Digital Signature (ideal ditaruh di environment variable)
SERVER_SECRET_KEY = os.environ.get("SECRET_KEY", "kunci-rahasia-kel5-tnk-2026").encode("utf-8")

# Memuat model dan image processor yang sudah dilatih
MODEL_DIR = "./saved_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

processor = ViTImageProcessor.from_pretrained(MODEL_DIR)
model = ViTForImageClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()


def is_valid_image_magic_bytes(data: bytes) -> bool:
    """Validasi header biner file (Magic Bytes) untuk mencegah upload file berbahaya."""
    if data.startswith(b"\xff\xd8\xff"):  # JPEG
        return True
    if data.startswith(b"\x89PNG\r\n\x1a\n"):  # PNG
        return True
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":  # WEBP
        return True
    return False


def generate_integrity_proof(image_bytes: bytes) -> dict:
    """Membuat SHA-256 hash dan HMAC-SHA256 digital signature untuk menjamin integritas data."""
    sha256_hash = hashlib.sha256(image_bytes).hexdigest()
    timestamp = str(int(time.time()))
    payload = f"{sha256_hash}:{timestamp}".encode("utf-8")
    signature = hmac.new(SERVER_SECRET_KEY, payload, hashlib.sha256).hexdigest()

    return {
        "algorithm": "SHA-256 + HMAC-SHA256",
        "sha256_checksum": sha256_hash,
        "digital_signature": signature,
        "timestamp_unix": timestamp
    }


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

    image_bytes = None
    image = None
    inputs = None

    try:
        # 1. ZERO-RETENTION: Baca file langsung ke RAM tanpa menyimpannya ke disk
        image_bytes = file.read()

        # 2. INPUT VALIDATION: Periksa Magic Bytes file
        if not is_valid_image_magic_bytes(image_bytes):
            return jsonify({"error": "Format file tidak valid atau terdeteksi anomali header."}), 400

        # Konversi gambar ke RGB di dalam memori
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # 3. INFERENSI AI (Deteksi Spoofing / Deepfake)
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]

        predicted_class_idx = torch.argmax(probabilities).item()
        predicted_label = model.config.id2label[predicted_class_idx]
        confidence = round(probabilities[predicted_class_idx].item() * 100, 2)

        if predicted_label == "Fake":
            result_text = "AI Generated Image (Fake)"
            integrity_proof = None
        else:
            result_text = "Real Image"
            # 4. DATA INTEGRITY: Terbitkan sertifikat hash & signature untuk gambar asli
            integrity_proof = generate_integrity_proof(image_bytes)

        return jsonify({
            "prediction": result_text,
            "label": predicted_label,
            "confidence": confidence,
            "security_metadata": {
                "transport_security": "HTTPS / TLS Encrypted",
                "privacy_policy": "Zero-Retention (In-Memory Processing, No Disk Storage)",
                "integrity_proof": integrity_proof
            }
        })

    except Exception as e:
        return jsonify({"error": f"Gagal memproses gambar: {str(e)}"}), 500

    finally:
        # 5. CONFIDENTIALITY: Hapus sisa data biometrik dari RAM setelah selesai
        del image_bytes, image, inputs
        gc.collect()


if __name__ == "__main__":
    # Menjalankan server dengan enkripsi HTTPS/TLS (akses via https://127.0.0.1:5000)
    app.run(host="0.0.0.0", port=5000, debug=True, ssl_context="adhoc")