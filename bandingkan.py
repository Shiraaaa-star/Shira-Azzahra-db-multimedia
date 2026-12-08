# bandingkan.py
# Membandingkan 3 pasang gambar (mirip, agak mirip, berbeda)

import cv2
import numpy as np


def ekstrak_fitur(nama_file):
    gambar = cv2.imread(nama_file)
    if gambar is None:
        print("Gagal membaca", nama_file)
        exit()
    gambar = cv2.resize(gambar, (256, 256))
    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    fitur = hist.flatten()
    return fitur / fitur.sum()


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


pasangan = [
    ("Mirip",      "mirip1.jpg",  "mirip2.jpg"),
    ("Agak mirip", "agak1.jpg",   "agak2.jpg"),
    ("Berbeda",    "beda1.jpg",   "beda2.jpg"),
]

for kategori, file_a, file_b in pasangan:
    skor = cosine_similarity(ekstrak_fitur(file_a), ekstrak_fitur(file_b))
    print(f"{kategori:<12} {file_a} vs {file_b}: {skor:.4f} ({skor * 100:.2f}%)")