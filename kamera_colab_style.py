import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
import os

# Load model
model = YOLO("best.pt")

# Buka kamera
cap = cv2.VideoCapture(0)

print("Tekan SPASI untuk foto, ESC untuk keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Tampilkan kamera dengan instruksi
    cv2.putText(frame, "TEKAN SPASI UNTUK FOTO", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "TEKAN ESC UNTUK KELUAR", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow("KAMERA", frame)
    
    key = cv2.waitKey(1)
    
    if key == 32:  # SPASI
        # Simpan foto
        cv2.imwrite("temp_foto.jpg", frame)
        
        # Deteksi
        results = model.predict("temp_foto.jpg", conf=0.25)
        
        # Ambil gambar hasil deteksi dari results
        img_rgb = results[0].plot()
        
        # Tampilkan seperti di Colab dengan matplotlib
        plt.figure(figsize=(12, 8))
        plt.imshow(img_rgb)
        plt.axis('off')
        plt.title("Hasil Deteksi Sawit", fontsize=14)
        plt.show()
        
        # Tampilkan statistik
        if len(results[0].boxes) > 0:
            healthy = sum(1 for b in results[0].boxes if model.names[int(b.cls[0])].lower() == "healthy")
            yellows = sum(1 for b in results[0].boxes if model.names[int(b.cls[0])].lower() == "yellows")
            print(f"Hasil: Healthy: {healthy}, Yellows: {yellows}")
    
    elif key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
os.remove("temp_foto.jpg")