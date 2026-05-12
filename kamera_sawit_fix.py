# ==========================================
# DETEKSI SAWIT DENGAN KAMERA
# TAMPILAN BOUNDING BOX + LABEL LANGSUNG
# ==========================================

import cv2
from ultralytics import YOLO
import os
import numpy as np

# Warna untuk terminal
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
RESET = '\033[0m'

print("=" * 60)
print("     DETEKSI SAWIT DENGAN KAMERA")
print("     (Dengan Bounding Box dan Label)")
print("=" * 60)

# 1. LOAD MODEL
print("\n[1] Loading model YOLO...")
model = YOLO("best.pt")
print(f"   {GREEN}✅ Model berhasil di-load!{RESET}")
print(f"   📊 Kelas: {model.names}")

# 2. BUKA KAMERA
print("\n[2] Membuka kamera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(f"   {RED}❌ GAGAL membuka kamera!{RESET}")
    exit()

print(f"   {GREEN}✅ Kamera berhasil dibuka!{RESET}")

# 3. INSTRUKSI
print("\n" + "=" * 60)
print("                    INSTRUKSI")
print("=" * 60)
print("   🟢 [SPASI]  → Ambil foto dan deteksi")
print("   🔴 [ESC]    → Keluar program")
print("=" * 60)

# 4. LOOP KAMERA
while True:
    ret, frame = cap.read()
    
    if not ret:
        print(f"{RED}❌ Gagal membaca frame{RESET}")
        break
    
    # Tampilkan instruksi di jendela
    cv2.putText(frame, "TEKAN SPASI UNTUK FOTO", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "TEKAN ESC UNTUK KELUAR", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow("KAMERA - DETEKSI SAWIT", frame)
    
    key = cv2.waitKey(1)
    
    # JIKA TEKAN SPASI
    if key == 32:
        print("\n" + "=" * 50)
        print(f"{YELLOW}📸 MENGAMBIL FOTO...{RESET}")
        
        # Simpan foto sementara
        foto_path = "temp_foto.jpg"
        cv2.imwrite(foto_path, frame)
        
        # DETEKSI DENGAN YOLO
        print("   🔍 Melakukan deteksi...")
        results = model.predict(
            source=foto_path,
            conf=0.25,
            save=False,
            verbose=False
        )
        
        # AMBIL GAMBAR HASIL DETEKSI DARI RESULTS
        # results[0].plot() akan menghasilkan gambar dengan bounding box dan label
        gambar_hasil = results[0].plot()
        
        # RESIZE GAMBAR AGAR MUAT DI LAYAR (opsional)
        tinggi, lebar = gambar_hasil.shape[:2]
        if lebar > 1000:
            scale = 800 / lebar
            baru_lebar = int(lebar * scale)
            baru_tinggi = int(tinggi * scale)
            gambar_hasil = cv2.resize(gambar_hasil, (baru_lebar, baru_tinggi))
        
        # TAMPILKAN GAMBAR HASIL DETEKSI
        cv2.imshow("HASIL DETEKSI - TEKAN ESC UNTUK TUTUP", gambar_hasil)
        
        # HITUNG DAN TAMPILKAN STATISTIK DI TERMINAL
        if len(results[0].boxes) > 0:
            print(f"   {GREEN}✅ Ditemukan {len(results[0].boxes)} objek sawit!{RESET}")
            print("\n   📊 DETAIL DETEKSI:")
            print("   " + "-" * 40)
            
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
                
                print(f"      🟢 {class_name} - confidence: {conf:.2f} - Status: {status}")
            
            # Ringkasan kesehatan
            total = healthy_count + yellows_count
            if total > 0:
                print("\n   " + "=" * 40)
                print("   📊 RINGKASAN KESEHATAN SAWIT:")
                print("   " + "=" * 40)
                print(f"      🌿 Healthy (Sehat)   : {healthy_count} ({healthy_count/total*100:.1f}%)")
                print(f"      🟡 Yellows (Kuning)  : {yellows_count} ({yellows_count/total*100:.1f}%)")
                
                if yellows_count > healthy_count:
                    print(f"\n      {RED}⚠️ PERINGATAN!{RESET} Lebih banyak sawit yang menguning!")
                    print("      Segera lakukan tindakan penanganan!")
                elif healthy_count > yellows_count:
                    print(f"\n      {GREEN}✅ BAIK{RESET} Sebagian besar sawit dalam kondisi sehat")
                else:
                    print(f"\n      🟡 Perlu perhatian khusus")
        else:
            print(f"   {RED}⚠️ Tidak ada objek sawit terdeteksi{RESET}")
            print("   Tips: Pastikan gambar tidak terlalu gelap/blur")
        
        print("=" * 50)
        print("\n   🔄 Tekan ESC di jendela hasil untuk kembali ke kamera...")
        
        # TUNGGU USER MENEKAN ESC DI JENDELA HASIL
        while True:
            if cv2.waitKey(1) == 27:  # ESC
                break
        
        # TUTUP JENDELA HASIL
        cv2.destroyWindow("HASIL DETEKSI - TEKAN ESC UNTUK TUTUP")
        
        # HAPUS FILE TEMPORARY
        if os.path.exists(foto_path):
            os.remove(foto_path)
    
    # JIKA TEKAN ESC
    elif key == 27:
        print("\n" + "=" * 60)
        print(f"{YELLOW}👋 Program selesai. Terima kasih!{RESET}")
        print("=" * 60)
        break

# CLEANUP
cap.release()
cv2.destroyAllWindows()
print("\n✅ Selesai!")