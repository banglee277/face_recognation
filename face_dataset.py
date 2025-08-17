import cv2
import os

# ====== PATH ======
dataset_path = "data_set_model"
person_name = "banglee"  # ganti sesuai nama orang
person_folder = os.path.join(dataset_path, person_name)

if not os.path.exists(person_folder):
    os.makedirs(person_folder)

# ====== CAMERA ======
cap = cv2.VideoCapture(0)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
max_photos = 100

print("📸 Mulai ambil foto untuk", person_name)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))
        file_path = os.path.join(person_folder, f"{person_name}_{count}.jpg")
        cv2.imwrite(file_path, face)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f"Foto ke-{count}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        print(f"✅ Foto {count} tersimpan: {file_path}")

    cv2.imshow("Capture Dataset", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if count >= max_photos:
        break

cap.release()
cv2.destroyAllWindows()
print("📂 Semua foto sudah disimpan di:", person_folder)
