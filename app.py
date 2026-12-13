"""
Flask API - Deteksi Indikasi Depresi pada Teks (TF-IDF + SVM)
Dataset: Sentiment & Mental Health Dataset (Reddit-Based), Maaz Kareem (Kaggle)
Penulis: Raditya Regalo Farhand (2455301155), Politeknik Caltex Riau

Endpoint:
  GET  /                    halaman Home
  GET  /klasifikasi         halaman Klasifikasi (mencoba model)
  GET  /tentang             halaman Tentang
  GET  /api/health          cek server hidup
  GET  /api/info            informasi model & metrik evaluasi
  POST /api/predict         prediksi satu teks      {"text": "..."}
  POST /api/predict/batch   prediksi banyak teks    {"texts": ["...", "..."]}
"""
import math
import os

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from model_svm import META, prediksi

MIN_KATA = 3
MAKS_KARAKTER = 20_000
MAKS_BATCH = 1000

DASAR = os.path.dirname(os.path.abspath(__file__))

# Semua file (template, CSS, model) berada langsung di folder proyek.
app = Flask(__name__, template_folder=DASAR, static_folder=None)
app.json.ensure_ascii = False
app.json.sort_keys = False


@app.route("/static/<path:filename>", endpoint="static")
def file_statis(filename):
    if filename != "style.css":
        abort(404)
    return send_from_directory(DASAR, filename, mimetype="text/css")


# ------------------------------------------------------------------ UTIL
def skor_ke_persen(skor):
    """Jarak ke hyperplane -> skala 0-1 (perkiraan, bukan probabilitas asli)."""
    return 1 / (1 + math.exp(-2 * skor))


def tingkat_keyakinan(skor):
    s = abs(skor)
    return "rendah" if s < 0.25 else "sedang" if s < 0.75 else "tinggi"


def periksa_teks(teks):
    """Kembalikan pesan error (str) jika teks tidak valid, None jika valid."""
    if not isinstance(teks, str) or not teks.strip():
        return "Field 'text' wajib diisi dengan teks (string)."
    if len(teks) > MAKS_KARAKTER:
        return f"Teks terlalu panjang (maksimal {MAKS_KARAKTER} karakter)."
    if len(teks.split()) < MIN_KATA:
        return f"Teks terlalu pendek. Masukkan minimal {MIN_KATA} kata dalam bahasa Inggris."
    return None


def analisis(teks, top_n=10):
    h = prediksi(teks)
    skor = h["skor_svm"]
    kata = sorted(h["kontribusi"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    hasil = {
        "prediksi": h["prediksi"],
        "skor_svm": round(skor, 4),
        "skor_depression_0_1": round(skor_ke_persen(skor), 4),
        "keyakinan": tingkat_keyakinan(skor),
        "jumlah_fitur_dikenali": len(h["kontribusi"]),
        "teks_bersih": h["teks_bersih"],
        "kata_berpengaruh": [
            {"kata": k, "kontribusi": round(v, 4), "arah": "Depression" if v > 0 else "Normal"}
            for k, v in kata
        ],
    }
    if hasil["jumlah_fitur_dikenali"] < 3:
        hasil["peringatan"] = "Sangat sedikit kata yang dikenali model, hasil kurang dapat diandalkan."
    return hasil


def ambil_json():
    data = request.get_json(silent=True)
    if data is None and request.form:
        data = request.form.to_dict()
    return data if isinstance(data, dict) else {}


@app.after_request
def izinkan_cors(resp):
    # agar API bisa dipanggil dari aplikasi/website lain
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


# ------------------------------------------------------------------ HALAMAN WEB
@app.get("/")
def beranda():
    return render_template("home.html", meta=META, halaman="home")


@app.get("/klasifikasi")
def klasifikasi():
    return render_template("klasifikasi.html", meta=META, halaman="klasifikasi")


@app.get("/tentang")
def tentang():
    return render_template("tentang.html", meta=META, halaman="tentang")



# ------------------------------------------------------------------ API
@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.get("/api/info")
def info():
    return jsonify(
        nama_model="TF-IDF (unigram + bigram) + Support Vector Machine (LinearSVC)",
        dataset="Sentiment & Mental Health Dataset (Reddit-Based), Maaz Kareem (Kaggle)",
        kelas=["Normal", "Depression"],
        jumlah_data=int(META["jumlah_data"]),
        jumlah_latih=int(META["jumlah_latih"]),
        jumlah_uji=int(META["jumlah_uji"]),
        jumlah_fitur=int(META["jumlah_fitur"]),
        parameter={"C": META["parameter_C"], "class_weight": META["class_weight"]},
        metrik_data_uji={
            "accuracy": float(META["accuracy"]),
            "precision_depression": float(META["precision"]),
            "recall_depression": float(META["recall"]),
            "f1_depression": float(META["f1"]),
            "roc_auc": float(META["roc_auc"]),
            "false_negative": int(META["false_negative"]),
            "false_positive": int(META["false_positive"]),
        },
        catatan="Proyek pembelajaran Machine Learning, bukan alat diagnosis medis atau psikologis.",
    )


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204
    teks = ambil_json().get("text")
    error = periksa_teks(teks)
    if error:
        return jsonify(error=error), 400
    return jsonify(text=teks, **analisis(teks))


@app.route("/api/predict/batch", methods=["POST", "OPTIONS"])
def predict_batch():
    if request.method == "OPTIONS":
        return "", 204
    daftar = ambil_json().get("texts")
    if not isinstance(daftar, list) or not daftar:
        return jsonify(error="Field 'texts' wajib berupa list teks, misalnya {\"texts\": [\"...\", \"...\"]}."), 400
    if len(daftar) > MAKS_BATCH:
        return jsonify(error=f"Maksimal {MAKS_BATCH} teks per permintaan."), 400

    hasil, hitung = [], {"Depression": 0, "Normal": 0, "Tidak valid": 0}
    for i, teks in enumerate(daftar):
        error = periksa_teks(teks)
        if error:
            hasil.append({"index": i, "text": teks, "error": error})
            hitung["Tidak valid"] += 1
            continue
        a = analisis(teks, top_n=3)
        hitung[a["prediksi"]] += 1
        hasil.append({"index": i, "text": teks, "prediksi": a["prediksi"], "skor_svm": a["skor_svm"],
                      "skor_depression_0_1": a["skor_depression_0_1"], "keyakinan": a["keyakinan"]})
    return jsonify(jumlah=len(daftar), ringkasan=hitung, hasil=hasil)


@app.errorhandler(404)
def tidak_ditemukan(_):
    return jsonify(error="Endpoint tidak ditemukan. Lihat dokumentasi di halaman utama (/)."), 404


@app.errorhandler(405)
def metode_salah(_):
    return jsonify(error="Metode HTTP tidak diizinkan untuk endpoint ini."), 405


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False)
