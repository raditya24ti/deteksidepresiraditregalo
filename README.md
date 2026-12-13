# Deteksi Indikasi Depresi (TF-IDF + SVM) - versi Vercel

Website + Flask API untuk proyek Machine Learning
Raditya Regalo Farhand (2455301155), Politeknik Caltex Riau.

## Struktur
- `app.py`            : aplikasi Flask (halaman Home, Klasifikasi, Tentang + REST API)
- `model_svm.py`      : inferensi TF-IDF + LinearSVC tanpa library tambahan
- `model/`            : bobot model dan kamus preprocessing hasil export notebook
- `templates/`        : halaman HTML
- `public/static/`    : CSS (disajikan langsung oleh CDN Vercel)
- `requirements.txt`  : hanya Flask

## Endpoint API
- `GET  /api/health`
- `GET  /api/info`
- `POST /api/predict`        body: {"text": "..."}
- `POST /api/predict/batch`  body: {"texts": ["...", "..."]}

## Menjalankan lokal
    pip install -r requirements.txt
    python -m flask --app app run

## Deploy ke Vercel (gratis, tidak perlu diperpanjang)
1. Upload isi folder ini ke repository GitHub baru.
2. Di vercel.com: Add New > Project > Import repository tersebut > Deploy.
   Vercel otomatis mendeteksi Flask dari `app.py`; tidak perlu pengaturan apa pun.
