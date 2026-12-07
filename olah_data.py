import os
import re
import numpy as np
import cv2

FOLDER = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = FOLDER
HASIL_DIR = os.path.join(FOLDER, "hasil")
KELAS = ["orang", "mobil"]
SISI_MAKS = 160
UKURAN = 32
UKURAN_CELL = 8
JUMLAH_BIN = 9
HAPUS_LATAR = True
SUBJEK_UJI = ["orang08", "orang09", "orang10", "mobil08", "mobil09", "mobil10"]
K = 3


def daftar_foto(kelas):
    folder = os.path.join(DATASET_DIR, kelas)
    hasil = []
    for nama in sorted(os.listdir(folder)):
        if nama.lower().endswith((".jpg", ".jpeg", ".png")):
            hasil.append(os.path.join(folder, nama))
    return hasil


def baca_foto(path):
    foto = cv2.imread(path)
    skala = SISI_MAKS / max(foto.shape[:2])
    if skala < 1:
        foto = cv2.resize(foto, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    return foto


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


def praproses(path, simpan_ke=None):
    foto = baca_foto(path)
    if HAPUS_LATAR:
        objek = hapus_latar(foto)
    else:
        objek = np.ones(foto.shape[:2], np.uint8)
    kanvas = potong_objek(foto, objek)
    abu = cv2.cvtColor(kanvas, cv2.COLOR_BGR2GRAY)
    kecil = cv2.resize(abu, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA)
    if simpan_ke is not None:
        os.makedirs(simpan_ke, exist_ok=True)
        nama = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(simpan_ke, nama + "_1_asli.jpg"), foto)
        cv2.imwrite(os.path.join(simpan_ke, nama + "_2_mask.png"), objek * 255)
        cv2.imwrite(os.path.join(simpan_ke, nama + "_3_kanvas.png"), kanvas)
        cv2.imwrite(os.path.join(simpan_ke, nama + "_4_abu32.png"), cv2.resize(kecil, (256, 256), interpolation=cv2.INTER_NEAREST))
    return kecil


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


def knn(fitur_baru, fitur_latih, label_latih, k):
    jarak = np.sqrt(((fitur_latih - fitur_baru) ** 2).sum(axis=1))
    terdekat = np.argsort(jarak)[:k]
    jumlah_orang = (label_latih[terdekat] == "orang").sum()
    jumlah_mobil = k - jumlah_orang
    if jumlah_orang > jumlah_mobil:
        return "orang"
    return "mobil"


os.makedirs(HASIL_DIR, exist_ok=True)
nama_semua, label_semua, subjek_semua, fitur_semua = [], [], [], []
for kelas in KELAS:
    for path in daftar_foto(kelas):
        nama = os.path.basename(path)
        bagian_nama = re.fullmatch(r"(orang|mobil)(\d{2})\s*[_-]\s*(\d+)", os.path.splitext(nama)[0])
        if bagian_nama is None:
            print("dilewati (nama harus berpola orang01_09.jpeg):", nama)
            continue
        nama_semua.append(nama)
        label_semua.append(kelas)
        subjek_semua.append(bagian_nama.group(1) + bagian_nama.group(2))
        fitur_semua.append(hitung_hog(praproses(path)))
label_semua = np.array(label_semua)
subjek_semua = np.array(subjek_semua)
fitur_semua = np.array(fitur_semua)
print("jumlah foto:", len(nama_semua), "| jumlah fitur per foto:", fitur_semua.shape[1])

semua_subjek = sorted(set(subjek_semua))
if len(SUBJEK_UJI) == 0:
    for kelas in KELAS:
        subjek_kelas = sorted(set(subjek_semua[label_semua == kelas]))
        jumlah_uji = max(1, round(0.2 * len(subjek_kelas)))
        SUBJEK_UJI = SUBJEK_UJI + [str(x) for x in subjek_kelas[-jumlah_uji:]]
for s in SUBJEK_UJI:
    if s not in semua_subjek:
        raise SystemExit("SUBJEK_UJI berisi '" + s + "' yang tidak ada. Subjek yang ditemukan: " + str(semua_subjek))


baris_metrik = []
def evaluasi(judul, kode, mask_uji):
    idx_uji = np.where(mask_uji)[0]
    idx_latih = np.where(~mask_uji)[0]
    print("\n==========", judul, "==========")
    if len(idx_uji) == 0 or len(idx_latih) == 0:
        print("data uji atau data latih kosong, skema ini dilewati")
        return
    x_latih, y_latih = fitur_semua[idx_latih], label_semua[idx_latih]
    x_uji, y_uji = fitur_semua[idx_uji], label_semua[idx_uji]
    print("data latih:", len(idx_latih), "foto | data uji:", len(idx_uji), "foto")
    sama = sum(bool(np.any(np.all(np.abs(x_latih - f) < 1e-9, axis=1))) for f in x_uji)
    print("foto uji yang fiturnya identik dengan foto latih:", sama, "dari", len(idx_uji))
    if sama > 0:
        print("PERINGATAN: ada foto uji yang sama dengan foto latih (foto duplikat). Akurasi akan terlihat tinggi dan tidak mewakili kemampuan sistem pada foto baru.")

    tabel = {a: {b: 0 for b in KELAS} for a in KELAS}
    with open(os.path.join(HASIL_DIR, "prediksi_uji_" + kode + ".csv"), "w") as f:
        for i in range(len(idx_uji)):
            prediksi = knn(x_uji[i], x_latih, y_latih, K)
            tabel[y_uji[i]][prediksi] += 1
            f.write(nama_semua[idx_uji[i]] + "," + y_uji[i] + "," + prediksi + "\n")
    benar = sum(tabel[a][a] for a in KELAS)
    akurasi = benar / len(idx_uji)
    print("akurasi (k =", K, "):", round(akurasi, 4))
    print("confusion matrix (baris = asli, kolom = prediksi):")
    print("        orang  mobil")
    for a in KELAS:
        print(a, "  ", tabel[a]["orang"], "    ", tabel[a]["mobil"])
    jumlah_p = jumlah_r = jumlah_f = 0
    for a in KELAS:
        tp = tabel[a][a]
        fp = sum(tabel[b][a] for b in KELAS if b != a)
        fn = sum(tabel[a][b] for b in KELAS if b != a)
        p = tp / (tp + fp) if tp + fp > 0 else 0
        r = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0
        jumlah_p, jumlah_r, jumlah_f = jumlah_p + p, jumlah_r + r, jumlah_f + f1
        print(a, "| precision:", round(p, 4), "| recall:", round(r, 4), "| f1:", round(f1, 4))
        baris_metrik.append([kode, a, p, r, f1, akurasi, len(idx_uji)])
    n = len(KELAS)
    print("rata-rata | precision:", round(jumlah_p / n, 4), "| recall:", round(jumlah_r / n, 4), "| f1:", round(jumlah_f / n, 4))
    baris_metrik.append([kode, "rata-rata", jumlah_p / n, jumlah_r / n, jumlah_f / n, akurasi, len(idx_uji)])
    for k in (1, 3, 5):
        jumlah_benar = sum(knn(x_uji[i], x_latih, y_latih, k) == y_uji[i] for i in range(len(idx_uji)))
        print("k =", k, "| akurasi =", round(jumlah_benar / len(idx_uji), 4))


mask_subjek = np.isin(subjek_semua, SUBJEK_UJI)
evaluasi("PEMBAGIAN DATA: latih = subjek 01-07, uji = subjek 08-10", "subjek", mask_subjek)

with open(os.path.join(HASIL_DIR, "fitur.csv"), "w") as f:
    for i in range(len(nama_semua)):
        bagian = "uji" if mask_subjek[i] else "latih"
        f.write(nama_semua[i] + "," + label_semua[i] + "," + bagian + "," + ",".join(str(round(v, 6)) for v in fitur_semua[i]) + "\n")
with open(os.path.join(HASIL_DIR, "metrik.csv"), "w") as f:
    f.write("skema,kelas,precision,recall,f1,akurasi,jumlah_uji\n")
    for b in baris_metrik:
        f.write(",".join([b[0], b[1]] + [str(round(v, 4)) for v in b[2:6]] + [str(b[6])]) + "\n")

contoh = daftar_foto("mobil")[0]
kecil = praproses(contoh, simpan_ke=HASIL_DIR)
praproses(daftar_foto("orang")[0], simpan_ke=HASIL_DIR)
np.savetxt(os.path.join(HASIL_DIR, "piksel_contoh.csv"), kecil, fmt="%d", delimiter=",")
np.savetxt(os.path.join(HASIL_DIR, "fitur_contoh.csv"), hitung_hog(kecil), fmt="%.6f")
besar, sudut = hitung_gradien(kecil)
baris, kolom = np.unravel_index(besar.argmax(), besar.shape)
print("\nfoto contoh:", os.path.basename(contoh))
print("piksel dengan tepi paling tajam: baris", baris, "kolom", kolom, "(isi ke Excel: Contoh_1_Piksel!B4 dan B5)")
print("berkas hasil tersimpan di:", HASIL_DIR)
