import os
import re
import subprocess
import numpy as np
import cv2

FOLDER = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = FOLDER
FILE_FITUR = os.path.join(FOLDER, "fitur_demo.csv")
FILE_FITUR_WEBCAM = os.path.join(FOLDER, "hasil", "fitur_webcam.csv")
KELAS = ["orang", "mobil"]
SUBJEK_LATIH = {kelas + "%02d" % nomor for kelas in KELAS for nomor in range(1, 8)}
SISI_MAKS = 160
UKURAN = 32
UKURAN_CELL = 8
JUMLAH_BIN = 9
K = 3
BATAS_JARAK = 2.0
SUMBER = 0
JUMLAH_FRAME_STABIL = 10
MINIMUM_VOTE_STABIL = 8
JEDA_ULANG_SUARA = 4.0
SUARA = {"id-ID": {"orang": "Ada orang", "mobil": "Ada mobil"},
         "en-US": {"orang": "Warning, person detected", "mobil": "Warning, car detected"}}


def hapus_latar(foto):
    tinggi, lebar = foto.shape[:2]
    mask = np.full((tinggi, lebar), cv2.GC_PR_BGD, np.uint8)
    b = max(1, int(min(tinggi, lebar) * 0.03))
    mask[:b, :] = cv2.GC_BGD
    mask[-b:, :] = cv2.GC_BGD
    mask[:, :b] = cv2.GC_BGD
    mask[:, -b:] = cv2.GC_BGD
    mask[int(tinggi*0.2):int(tinggi*0.8), int(lebar*0.3):int(lebar*0.7)] = cv2.GC_PR_FGD
    mask[int(tinggi*0.4):int(tinggi*0.6), int(lebar*0.46):int(lebar*0.54)] = cv2.GC_FGD

    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    cv2.grabCut(foto, mask, None, bg, fg, 5, cv2.GC_INIT_WITH_MASK)
    objek = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    n, label, stat, _ = cv2.connectedComponentsWithStats(objek)
    if n > 1:
        terbesar = 1 + np.argmax(stat[1:, cv2.CC_STAT_AREA])
        objek = (label == terbesar).astype(np.uint8)
    return objek


def potong_objek(foto, objek):
    putih = np.full_like(foto, 255)
    putih[objek == 1] = foto[objek == 1]
    y, x = np.where(objek == 1)
    if len(y) == 0:
        return putih
    potongan = putih[y.min():y.max()+1, x.min():x.max()+1]
    t, l = potongan.shape[:2]
    sisi = max(t, l)
    kanvas = np.full((sisi, sisi, 3), 255, np.uint8)
    atas = (sisi - t) // 2
    kiri = (sisi - l) // 2
    kanvas[atas:atas+t, kiri:kiri+l] = potongan
    return kanvas


def proses(foto):
    skala = SISI_MAKS / max(foto.shape[:2])
    foto = cv2.resize(foto, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    objek = hapus_latar(foto)
    kanvas = potong_objek(foto, objek)
    abu = cv2.cvtColor(kanvas, cv2.COLOR_BGR2GRAY)
    kecil = cv2.resize(abu, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA)
    return kanvas, kecil


def hitung_gradien(gambar):
    g = gambar.astype(float)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    besar = np.sqrt(gx**2 + gy**2)
    sudut = np.degrees(np.arctan2(gy, gx)) % 180
    return besar, sudut


def hitung_hog(gambar):
    besar, sudut = hitung_gradien(gambar)
    nomor_bin = (sudut // (180 / JUMLAH_BIN)).astype(int)

    n = UKURAN // UKURAN_CELL
    hist = np.zeros((n, n, JUMLAH_BIN))
    for i in range(n):
        for j in range(n):
            b = nomor_bin[i*UKURAN_CELL:(i+1)*UKURAN_CELL, j*UKURAN_CELL:(j+1)*UKURAN_CELL]
            m = besar[i*UKURAN_CELL:(i+1)*UKURAN_CELL, j*UKURAN_CELL:(j+1)*UKURAN_CELL]
            for k in range(JUMLAH_BIN):
                hist[i, j, k] = m[b == k].sum()

    fitur = []
    for i in range(0, n, 2):
        for j in range(0, n, 2):
            blok = hist[i:i+2, j:j+2, :].flatten()
            blok = blok / np.sqrt((blok**2).sum() + 1e-6)
            fitur.extend(blok)
    return np.array(fitur)


def muat_data():
    foto_dataset = []
    for nomor, kelas in enumerate(KELAS):
        folder = os.path.join(DATASET_DIR, kelas)
        for nama in sorted(os.listdir(folder)):
            subjek = re.match(r"(orang|mobil)(\d{2})", os.path.splitext(nama)[0])
            if (nama.lower().endswith((".jpg", ".jpeg", ".png"))
                    and subjek is not None
                    and subjek.group(1) + subjek.group(2) in SUBJEK_LATIH):
                foto_dataset.append((nomor, os.path.join(folder, nama)))

    if os.path.exists(FILE_FITUR):
        data = np.loadtxt(FILE_FITUR, delimiter=",", ndmin=2)
        if data.shape == (len(foto_dataset), 145):
            return data[:, 1:], data[:, 0].astype(int)
        print("cache fitur lama tidak cocok dengan jumlah foto; menghitung ulang seluruh data latih...")

    if not os.path.exists(FILE_FITUR) or data.shape != (len(foto_dataset), 145):
        print("menghitung fitur dari foto dataset, tunggu sebentar...")
        baris = []
        for nomor, path in foto_dataset:
            foto = cv2.imread(path)
            if foto is None:
                raise ValueError("Foto tidak dapat dibaca: " + path)
            _, kecil = proses(foto)
            baris.append([nomor] + list(hitung_hog(kecil)))
        np.savetxt(FILE_FITUR, np.array(baris), delimiter=",")
    data = np.loadtxt(FILE_FITUR, delimiter=",")
    return data[:, 1:], data[:, 0].astype(int)


def knn(fitur_baru):
    jarak = np.sqrt(((fitur_latih - fitur_baru) ** 2).sum(axis=1))
    terdekat = np.argsort(jarak)[:K]
    suara = np.bincount(label_latih[terdekat], minlength=len(KELAS))
    return suara.argmax(), jarak[terdekat[0]]


def cari_suara():
    perintah = ("Add-Type -AssemblyName System.Speech; "
                "(New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices() | "
                "ForEach-Object { $_.VoiceInfo.Name + '|' + $_.VoiceInfo.Culture.Name }")
    hasil = subprocess.run(["powershell", "-NoProfile", "-Command", perintah], capture_output=True, text=True)
    daftar = [baris.strip().split("|") for baris in hasil.stdout.splitlines() if "|" in baris]
    for bahasa in ("id-ID", "en-US"):
        for nama, budaya in daftar:
            if budaya == bahasa:
                return nama, bahasa
    return None, None


def bicara(kalimat):
    global proses_suara
    if proses_suara is not None and proses_suara.poll() is None:
        return False
    perintah = ("Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.SelectVoice('" + nama_suara + "'); "
                "$s.Speak('" + kalimat + "')")
    proses_suara = subprocess.Popen(["powershell", "-NoProfile", "-Command", perintah])
    return True


fitur_latih, label_latih = muat_data()
nama_suara, bahasa_suara = cari_suara()
proses_suara = None
if nama_suara is None:
    print("tidak ada suara Windows yang terpasang, peringatan hanya tampil di layar")
else:
    print("suara:", nama_suara, "(" + bahasa_suara + ")")
print("data latih:", len(label_latih), "foto | webcam = data uji terpisah | s = simpan fitur uji | q = keluar")

kamera = cv2.VideoCapture(SUMBER)
riwayat = []
waktu_lalu = cv2.getTickCount()
status_terakhir = None
waktu_suara = 0.0

while True:
    ada, frame = kamera.read()
    if not ada:
        break

    kanvas, kecil = proses(frame)
    fitur_baru = hitung_hog(kecil)
    hasil, jarak_min = knn(fitur_baru)

    riwayat.append(hasil if jarak_min <= BATAS_JARAK else -1)
    riwayat = riwayat[-JUMLAH_FRAME_STABIL:]
    suara_kelas = np.bincount(np.array([r for r in riwayat if r >= 0], dtype=int), minlength=len(KELAS))
    pilihan = suara_kelas.argmax()
    yakin = len(riwayat) == JUMLAH_FRAME_STABIL and suara_kelas[pilihan] >= MINIMUM_VOTE_STABIL
    teks = KELAS[pilihan] if yakin else "tidak yakin"

    sekarang = cv2.getTickCount()
    fps = cv2.getTickFrequency() / (sekarang - waktu_lalu)
    waktu_lalu = sekarang
    detik = sekarang / cv2.getTickFrequency()

    if not yakin:
        status_terakhir = teks
    elif teks != status_terakhir or detik - waktu_suara >= JEDA_ULANG_SUARA:
        if nama_suara is not None and teks in SUARA[bahasa_suara]:
            if bicara(SUARA[bahasa_suara][teks]):
                print("deteksi:", teks)
                status_terakhir = teks
                waktu_suara = detik
        else:
            print("deteksi:", teks)
            status_terakhir = teks
            waktu_suara = detik

    tampilan = frame.copy()
    cv2.rectangle(tampilan, (0, 0), (440, 85), (0, 0, 0), -1)
    warna = (0, 200, 0) if yakin else (0, 165, 255)
    cv2.putText(tampilan, "Prediksi: " + teks, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, warna, 2)
    cv2.putText(tampilan, "Jarak: %.2f  FPS: %.1f" % (jarak_min, fps), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Kamera", tampilan)

    kiri = cv2.resize(kanvas, (256, 256))
    kanan = cv2.cvtColor(cv2.resize(kecil, (256, 256), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    cv2.imshow("Praproses", np.hstack([kiri, kanan]))

    tombol = cv2.waitKey(1) & 0xFF
    if tombol == ord("q"):
        break
    if tombol == ord("s"):
        os.makedirs(os.path.dirname(FILE_FITUR_WEBCAM), exist_ok=True)
        np.savetxt(FILE_FITUR_WEBCAM, fitur_baru.reshape(1, -1), fmt="%.6f", delimiter=",")
        print("fitur uji webcam tersimpan:", FILE_FITUR_WEBCAM)

kamera.release()
cv2.destroyAllWindows()
