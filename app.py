import os
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, request, render_template, redirect, url_for, flash
from class_names import class_names 

# 1. Inisialisasi Flask dan konfigurasi folder upload
app = Flask(__name__)
app.secret_key = "secret-key"  # diperlukan untuk flash messages
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

# 2. Load model SavedModel
#   – asumsikan folder "model/" berisi saved_model.pb + folder variables/
model = tf.saved_model.load("model")
infer = model.signatures['serving_default']  # gunakan signature default

# 3. Fungsi klasifikasi dengan deteksi non-batik
def classify_image(path):
    # Baca gambar, ubah ukuran, normalisasi
    img = Image.open(path).convert("RGB")
    img = img.resize((128, 128))
    arr = np.array(img).astype(np.float32) / 255.0
    tensor = tf.expand_dims(arr, axis=0)  # shape (1,128,128,3)

    # Panggil model
    outputs = infer(tf.constant(tensor))
    logits = list(outputs.values())[0]
    probabilities = tf.nn.softmax(logits).numpy()[0]
    pred_idx = int(tf.argmax(logits, axis=1).numpy()[0])
    max_confidence = float(probabilities[pred_idx])

    CONFIDENCE_THRESHOLD = 0.90
    if max_confidence < CONFIDENCE_THRESHOLD:
        return "Tidak termasuk batik nitik", max_confidence
    else:
        return class_names[pred_idx], max_confidence


# 4. Route utama
@app.route("/", methods=["GET", "POST"])
def index():
    predicted_class = None
    image_path = None
    confidence_score = None

    if request.method == "POST":
        # 4.a. Validasi file
        if 'file' not in request.files:
            flash("Tidak ada file yang di‐upload!")
            return redirect(request.url)

        f = request.files['file']
        if f.filename == "":
            flash("Nama file kosong!")
            return redirect(request.url)
        
        # 4.a.1 Validasi ekstensi file
        allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
        file_extension = f.filename.rsplit('.', 1)[1].lower() if '.' in f.filename else ''
        
        if file_extension not in allowed_extensions:
            flash("Format file tidak didukung! Gunakan: PNG, JPG, JPEG, GIF, atau BMP")
            return redirect(request.url)

        # 4.b. Simpan file
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], f.filename)
        f.save(save_path)
        image_path = f.filename  # untuk ditampilkan di template

        # 4.c. Klasifikasi
        try:
            predicted_class, confidence_score = classify_image(save_path)
        except Exception as e:
            flash(f"Error dalam klasifikasi: {str(e)}")
            return redirect(request.url)

    # 4.d. Render form + hasil (jika ada)
    return render_template(
        "index.html",
        predicted_class=predicted_class,
        image_path=image_path,
        confidence_score=confidence_score
    )

# 5. Jalankan
if __name__ == "__main__":
    app.run(debug=True)