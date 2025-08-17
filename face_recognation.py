import cv2
import numpy as np
import os
import requests
from datetime import datetime
import time

# ====== KONFIGURASI TELEGRAM ======
TOKEN = "8325775090:AAH5pCRxOCcoX5rLuqNEJGj6womPjkfuZZg"  
CHAT_ID = "7033858750"  
URL_SEND_MESSAGE = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
URL_SEND_PHOTO = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"

# ====== KONFIGURASI FACE RECOGNITION ======
dataset_path = "data_set_model"   
trainer_path = "trainer"          
haar_file = "haarcascade_frontalface_default.xml"  

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(os.path.join(trainer_path, "trainer.yml"))

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + haar_file)

# Ambil daftar nama dari dataset
names = os.listdir(dataset_path)

# ====== FUNGSI UNTUK KIRIM NOTIFIKASI ======
def kirim_notif(nama, foto_path):
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pesan = f"🚪 Ruangan telah digunakan oleh {nama} pada {waktu}"
    requests.post(URL_SEND_MESSAGE, data={"chat_id": CHAT_ID, "text": pesan})
    with open(foto_path, "rb") as foto:
        requests.post(URL_SEND_PHOTO, data={"chat_id": CHAT_ID}, files={"photo": foto})

# ====== VARIABEL CONTROL ======
last_notif_time = {}   # simpan waktu notif per orang
cooldown = 60          # cooldown per orang (detik)
threshold = 75         # minimal akurasi %

# ====== PROSES DETEKSI WAJAH ======
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membuka kamera")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    detected_names = []

    for (x, y, w, h) in faces:
        face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))  # normalisasi ukuran
        id_, confidence = recognizer.predict(face_img)

        accuracy = 100 - confidence  # ubah confidence jadi akurasi %

        if accuracy >= threshold:
            nama = names[id_]
            detected_names.append(nama)

            cv2.putText(frame, f"{nama} ({round(accuracy,2)}%)", (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            now = time.time()
            if (nama not in last_notif_time) or (now - last_notif_time[nama] > cooldown):
                foto_path = "detected_face.jpg"
                cv2.imwrite(foto_path, frame)
                kirim_notif(nama, foto_path)
                last_notif_time[nama] = now
        else:
            cv2.putText(frame, "tidak dikenal", (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
