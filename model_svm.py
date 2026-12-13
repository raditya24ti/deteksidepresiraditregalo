"""
Model SVM + preprocessing untuk aplikasi web.

Bobot model (TF-IDF + LinearSVC) dan kamus preprocessing dibaca dari folder
model/, yaitu file hasil ekspor notebook "Klasifikasi_Depresi_Reddit_SVM_Level1.ipynb"
sehingga hasil prediksi web identik dengan notebook, tanpa perlu scikit-learn atau NLTK.

Skor SVM = sum(bobot_TF-IDF[kata] * koefisien[kata]) + intercept
  > 0 -> Depression, <= 0 -> Normal
"""
import html
import math
import os
import re
from collections import Counter
from functools import lru_cache

_DASAR = os.path.dirname(os.path.abspath(__file__))
# File model boleh berada di subfolder model/ atau langsung di folder proyek.
FOLDER = os.path.join(_DASAR, "model")
if not os.path.isdir(FOLDER):
    FOLDER = _DASAR


def _baca(nama):
    with open(os.path.join(FOLDER, nama), encoding="utf-8") as f:
        return [b.rstrip("\n") for b in f if b.rstrip("\n")]


# ------------------------------------------------------------------ MEMUAT FILE MODEL
KONTRAKSI = dict(b.split("\t", 1) for b in _baca("kontraksi.tsv"))   # urutan dipertahankan
SLANG = dict(b.split("\t", 1) for b in _baca("slang.tsv"))
STOPWORDS = set(_baca("stopwords.txt"))
KOSAKATA_INGGRIS = set(_baca("kosakata.txt"))
LEMMA = dict(b.split("\t", 1) for b in _baca("lemma.tsv"))

IDF, KOEF = {}, {}
for _b in _baca("model_vocab.tsv"):
    _t, _i, _c = _b.split("\t")
    IDF[_t] = float(_i)
    KOEF[_t] = float(_c)

META = dict(b.split("=", 1) for b in _baca("model_meta.properties"))
INTERCEPT = float(META["intercept"])

# ------------------------------------------------------------------ PREPROCESSING (sama dengan notebook)
RE_URL = re.compile(r"http\S+|www\.\S+")
RE_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
RE_MENTION = re.compile(r"(?:^|\s)/?[ur]/\w+")
RE_EMAIL = re.compile(r"\S+@\S+")
RE_NON_HURUF = re.compile(r"[^a-z\s]")
RE_SPASI = re.compile(r"\s+")
RE_ULANG = re.compile(r"([a-z])\1{2,}")
RE_TOKEN = re.compile(r"(?u)\b\w\w+\b")   # token_pattern bawaan TfidfVectorizer


def case_folding(teks):
    return teks.lower()


def noise_removal(teks):
    teks = html.unescape(html.unescape(teks))
    teks = teks.replace("​", " ")
    teks = teks.replace("’", "'").replace("‘", "'")
    teks = RE_MD_LINK.sub(r"\1", teks)
    teks = RE_URL.sub(" ", teks)
    teks = RE_EMAIL.sub(" ", teks)
    teks = RE_MENTION.sub(" ", teks)
    return teks


def ekspansi_kontraksi(teks):
    for k, v in KONTRAKSI.items():
        teks = teks.replace(k, v)
    return teks


def hapus_simbol_angka(teks):
    teks = RE_NON_HURUF.sub(" ", teks)
    return RE_SPASI.sub(" ", teks).strip()


@lru_cache(maxsize=None)
def perbaiki_huruf_berulang(kata):
    if not RE_ULANG.search(kata):
        return kata
    dua = RE_ULANG.sub(r"\1\1", kata)
    if dua in KOSAKATA_INGGRIS:
        return dua
    satu = RE_ULANG.sub(r"\1", kata)
    return satu if satu in KOSAKATA_INGGRIS else dua


def normalisasi_token(tokens):
    hasil = []
    for t in tokens:
        t = perbaiki_huruf_berulang(t)
        hasil.extend(SLANG.get(t, t).split())
    return hasil


def hapus_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t == "i")]


def lemmatize(kata):
    return LEMMA.get(kata, kata)


def preprocess(teks):
    teks = case_folding(str(teks))
    teks = noise_removal(teks)
    teks = ekspansi_kontraksi(teks)
    teks = hapus_simbol_angka(teks)
    tokens = normalisasi_token(teks.split())
    tokens = hapus_stopwords(tokens)
    tokens = [lemmatize(t) for t in tokens]
    return " ".join(tokens)


# ------------------------------------------------------------------ TF-IDF + SVM
def tfidf(bersih):
    """Vektor TF-IDF (unigram + bigram, sublinear_tf, norma L2) -> {fitur: bobot}."""
    tok = RE_TOKEN.findall(bersih)
    ngram = tok + [f"{a} {b}" for a, b in zip(tok, tok[1:])]
    tf = Counter(g for g in ngram if g in IDF)
    vek = {g: (1.0 + math.log(n)) * IDF[g] for g, n in tf.items()}
    norma = math.sqrt(sum(v * v for v in vek.values()))
    return {g: v / norma for g, v in vek.items()} if norma > 0 else {}


def skor_svm(bersih):
    """Jarak ke hyperplane SVM beserta vektor TF-IDF-nya."""
    vek = tfidf(bersih)
    return sum(v * KOEF[g] for g, v in vek.items()) + INTERCEPT, vek


def prediksi(teks):
    bersih = preprocess(teks)
    skor, vek = skor_svm(bersih)
    return {
        "prediksi": "Depression" if skor > 0 else "Normal",
        "skor_svm": skor,
        "teks_bersih": bersih,
        "kontribusi": {g: v * KOEF[g] for g, v in vek.items()},
    }
