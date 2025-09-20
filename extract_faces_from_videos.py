import cv2
import os

# Path where videos are stored
video_dir = 'train_sample_videos'

# Output folders
output_fake = 'train_dataset/fake_train_data'
output_real = 'train_dataset/real_train_data'

# Create output folders if not exist
os.makedirs(output_fake, exist_ok=True)
os.makedirs(output_real, exist_ok=True)

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Loop through each video
for filename in os.listdir(video_dir):
    if filename.endswith('.mp4') or filename.endswith('.avi'):
        print(f"[INFO] Processing video: {filename}")
        video_path = os.path.join(video_dir, filename)
        cap = cv2.VideoCapture(video_path)

        frame_count = 0
        face_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break  # End of video

            frame_count += 1

            # Resize frame for faster processing
            resized_frame = cv2.resize(frame, (640, 360))
            gray = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            for (x, y, w, h) in faces:
                face = resized_frame[y:y+h, x:x+w]
                face = cv2.resize(face, (64, 64))

                # Decide if it's real or fake based on filename
                if 'fake' in filename.lower():
                    save_path = os.path.join(output_fake, f"fake_{filename}_{face_count}.jpg")
                else:
                    save_path = os.path.join(output_real, f"real_{filename}_{face_count}.jpg")

                cv2.imwrite(save_path, face)
                face_count += 1

        cap.release()
        print(f"[DONE] {filename}: {face_count} faces saved\n")
