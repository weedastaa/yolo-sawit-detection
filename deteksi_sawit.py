# ==========================================
# DETEKSI SAWIT - HASIL SEPERTI DI GOOGLE COLAB
# ==========================================

from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import os
import glob

# Warna untuk terminal
GREEN = '\033[92m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RED = '\033[91m'
RESET = '\033[0m'

print("=" * 60)
print("     DETEKSI SAWIT (Seperti di Google Colab)")
print("=" * 60)

# 1. LOAD MODEL
print("\n[1] Loading model YOLO...")
model = YOLO("best.pt")
print(f"   {GREEN}✅ Model berhasil di-load!{RESET}")
print(f"   📊 Kelas: {model.names}")

# 2. CARI GAMBAR TEST
print("\n[2] Mencari gambar test...")

# Cek apakah ada folder data_test
if os.path.exists("data_test"):
    gambar = glob.glob("data_test/**/*.jpg", recursive=True) + \
             glob.glob("data_test/**/*.png", recursive=True) + \
             glob.glob("data_test/**/*.jpeg", recursive=True)
else:
    gambar = glob.glob("*.jpg") + glob.glob("*.png") + glob.glob("*.jpeg")

if len(gambar) == 0:
    print(f"   {RED}❌ Tidak ada gambar ditemukan!{RESET}")
    print("   Taruh gambar di folder data_test/ atau di folder ini")
    exit()

print(f"   {GREEN}✅ Ditemukan {len(gambar)} gambar{RESET}")
for g in gambar[:5]:
    print(f"      - {g}")

# 3. DETEKSI SATU PER SATU (biar bisa ditampilkan seperti Colab)
for idx, img_path in enumerate(gambar):
    print(f"\n{'='*60}")
    print(f"📷 GAMBAR {idx+1}/{len(gambar)}: {img_path}")
    print(f"{'='*60}")
    
    # Jalankan deteksi
    results = model.predict(
        source=img_path,
        conf=0.25,
        save=False,  # Jangan save otomatis, kita akan save manual
        verbose=False
    )
    
    # Ambil gambar asli
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Gambar bounding box manual (biar lebih rapi)
    for box in results[0].boxes:
        # Ambil koordinat
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        
        # Pilih warna berdasarkan kelas
        if class_name.lower() == "healthy":
            color = (0, 255, 0)  # Hijau
        elif class_name.lower() == "yellows":
            color = (0, 255, 255)  # Kuning
        else:
            color = (255, 0, 0)  # Biru
        
        # Gambar kotak
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 2)
        
        # Buat label dengan confidence
        label = f"{class_name} {conf:.2f}"
        
        # Ukuran teks
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        
        # Gambar background teks
        cv2.rectangle(img_rgb, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)
        
        # Gambar teks
        cv2.putText(img_rgb, label, (x1, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # Tampilkan hasil dengan matplotlib (seperti di Colab)
    plt.figure(figsize=(12, 8))
    plt.imshow(img_rgb)
    plt.axis('off')
    plt.title(f"Hasil Deteksi: {os.path.basename(img_path)}", fontsize=14)
    plt.show()
    
    # Tampilkan ringkasan deteksi di terminal
    if len(results[0].boxes) > 0:
        print(f"\n   {GREEN}✅ Ditemukan {len(results[0].boxes)} objek:{RESET}")
        
        # Hitung statistik
        healthy_count = 0
        yellows_count = 0
        
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[class_id]
            
            if class_name.lower() == "healthy":
                healthy_count += 1
                status = f"{GREEN}SEHAT{RESET}"
            elif class_name.lower() == "yellows":
                yellows_count += 1
                status = f"{YELLOW}KUNING (AWAL SERANGAN){RESET}"
            else:
                status = class_name
            
            print(f"      🟢 {class_name} (confidence: {conf:.2f}) - Status: {status}")
        
        # Tampilkan ringkasan kesehatan
        total = healthy_count + yellows_count
        if total > 0:
            print(f"\n   📊 RINGKASAN KESEHATAN:")
            print(f"      🌿 Healthy (Sehat)   : {healthy_count} ({healthy_count/total*100:.1f}%)")
            print(f"      🟡 Yellows (Kuning)  : {yellows_count} ({yellows_count/total*100:.1f}%)")
            
            if yellows_count > healthy_count:
                print(f"      {RED}⚠️ PERHATIAN! Lebih banyak sawit yang menguning!{RESET}")
            elif healthy_count > yellows_count:
                print(f"      {GREEN}✅ Sebagian besar sawit dalam kondisi sehat{RESET}")
    else:
        print(f"\n   {RED}⚠️ Tidak ada objek sawit terdeteksi{RESET}")
        print("   Tips: Pastikan gambar tidak terlalu gelap atau blur")

print(f"\n{'='*60}")
print(f"{GREEN}✅ SEMUA GAMBAR SELESAI DIDETEKSI!{RESET}")
print(f"{'='*60}")