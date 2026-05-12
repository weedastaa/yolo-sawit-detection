# ==========================================
# DETEKSI SAWIT DENGAN KAMERA
# LINUX MINT + OPENCV + YOLO
# VERSI DENGAN PATH OTOMATIS
# ==========================================

import cv2
from ultralytics import YOLO
import os
import glob

# Warna untuk terminal
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
RESET = '\033[0m'

print("=" * 60)
print("     DETEKSI SAWIT DENGAN KAMERA")
print("=" * 60)

# 1. CEK FILE best.pt
print("\n[1] Mengecek file model...")
if os.path.exists("best.pt"):
    print(f"   {GREEN}✅ best.pt ditemukan{RESET}")
else:
    print(f"   {RED}❌ best.pt TIDAK ditemukan{RESET}")
    print("   Pastikan file best.pt ada di folder ini")
    exit()

# 2. LOAD MODEL YOLO
print("\n[2] Loading model YOLO...")
model = YOLO("best.pt")
print(f"   {GREEN}✅ Model berhasil di-load!{RESET}")
print(f"   📊 Kelas: {model.names}")

# 3. BUKA KAMERA
print("\n[3] Membuka kamera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(f"   {RED}❌ GAGAL membuka kamera!{RESET}")
    print("   Cek koneksi kamera")
    exit()

print(f"   {GREEN}✅ Kamera berhasil dibuka!{RESET}")

# 4. INSTRUKSI
print("\n" + "=" * 60)
print("                    INSTRUKSI")
print("=" * 60)
print("   🟢 [SPASI]  → Ambil foto dan deteksi")
print("   🔴 [ESC]    → Keluar program")
print("=" * 60)

print("\n📷 Menampilkan jendela kamera...")

# 5. LOOP KAMERA
while True:
    ret, frame = cap.read()
    
    if not ret:
        print(f"{RED}❌ Gagal membaca frame{RESET}")
        break
    
    # Tampilkan instruksi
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
        foto_path = "foto_sawit_temp.jpg"
        cv2.imwrite(foto_path, frame)
        
        # HAPUS FOLDER HASIL SEBELUMNYA (biar gak numpuk)
        import shutil
        if os.path.exists("runs/detect/kamera"):
            shutil.rmtree("runs/detect/kamera")
        
        # Deteksi dengan YOLO (pakai folder tetap)
        print("   🔍 Melakukan deteksi...")
        results = model.predict(
            source=foto_path,
            conf=0.25,
            save=True,
            project="runs/detect",
            name="kamera",
            exist_ok=True  # <-- INI PENTING! Biar gak bikin folder baru
        )
        
        # Cari hasil deteksi (PASTI ada di sini)
        hasil_path = "runs/detect/kamera/foto_sawit_temp.jpg"
        
        if os.path.exists(hasil_path):
            # Baca gambar hasil
            hasil_img = cv2.imread(hasil_path)
            
            # Resize biar muat di layar (opsional)
            tinggi = hasil_img.shape[0]
            lebar = hasil_img.shape[1]
            if lebar > 1000:
                scale = 800 / lebar
                baru_lebar = int(lebar * scale)
                baru_tinggi = int(tinggi * scale)
                hasil_img = cv2.resize(hasil_img, (baru_lebar, baru_tinggi))
            
            # Tampilkan hasil
            cv2.imshow("HASIL DETEKSI - TEKAN ESC UNTUK TUTUP", hasil_img)
            
            # Hitung jumlah objek
            if len(results[0].boxes) > 0:
                print(f"   {GREEN}✅ Ditemukan {len(results[0].boxes)} objek!{RESET}")
                
                # Detail setiap objek
                print("\n   📊 DETAIL DETEKSI:")
                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = model.names[class_id]
                    
                    # Kasih warna status kesehatan
                    if class_name.lower() == "healthy":
                        status = f"{GREEN}SEHAT{RESET}"
                    elif class_name.lower() == "yellows":
                        status = f"{YELLOW}KUNING (AWAL SERANGAN){RESET}"
                    else:
                        status = class_name
                    
                    print(f"      🟢 {class_name} - confidence: {conf:.2f} - Status: {status}")
            else:
                print(f"   {RED}⚠️ Tidak ada objek sawit terdeteksi{RESET}")
                print("   Tips: Pastikan gambar tidak terlalu gelap/blur")
            
            # Hapus file temporary
            os.remove(foto_path)
            
            # Tunggu user
            print("\n   Tekan ESC untuk kembali ke kamera...")
            while True:
                if cv2.waitKey(1) == 27:
                    break
            cv2.destroyWindow("HASIL DETEKSI - TEKAN ESC UNTUK TUTUP")
        else:
            print(f"   {RED}❌ Hasil deteksi tidak ditemukan{RESET}")
            print(f"   Dicari di: {hasil_path}")
            
            # Coba cari manual di folder mana pun
            semua_hasil = glob.glob("runs/detect/**/*.jpg", recursive=True)
            print(f"   File hasil yang tersedia: {semua_hasil}")
        
        print("=" * 50)
    
    # JIKA TEKAN ESC
    elif key == 27:
        print("\n" + "=" * 60)
        print(f"{YELLOW}👋 Program selesai. Terima kasih!{RESET}")
        print("=" * 60)
        break

# 6. CLEANUP
cap.release()
cv2.destroyAllWindows()

# Hapus file temporary jika ada
if os.path.exists("foto_sawit_temp.jpg"):
    os.remove("foto_sawit_temp.jpg")
    
print("\n✅ Selesai!")