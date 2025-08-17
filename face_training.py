import cv2
import os
import time

# ====== KONFIGURASI ======
dataset_path = "data_set_model"
person_name = "banglee"   # folder nama orang
person_path = os.path.join(dataset_path, person_name)

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

if not os.path.exists(person_path):
    os.makedirs(person_path)

# ====== OPEN CAMERA ======
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # lebar
cam.set(4, 480)  # tinggi

face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

print("[INFO] Mulai ambil dataset wajah, tekan CTRL+C untuk berhenti...")
count = 0

try:
    while True:
        ret, frame = cam.read()
        if not ret:
            print("[ERROR] Kamera tidak terbaca")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            file_name = os.path.join(person_path, f"{str(count)}.jpg")
            cv2.imwrite(file_name, face_img)

            print(f"[INFO] Foto ke-{count} disimpan di {file_name}")

            # tampilkan hasil
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.imshow('Pengambilan Dataset', frame)

        # jeda 3 detik antar foto
        time.sleep(3)

        # stop setelah 30 foto
        if count >= 30:
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("[INFO] Pengambilan dataset dihentikan oleh user.")

print("[INFO] Dataset selesai dibuat.")
cam.release()
cv2.destroyAllWindows()
