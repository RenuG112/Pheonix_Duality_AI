# Add these imports at the top
from moviepy.editor import VideoFileClip
import shutil
from tkinter import filedialog, messagebox

# Add this function at the bottom of your code (before mainloop)
def classify_video():
    from moviepy.editor import VideoFileClip
    import shutil

    # Select video file
    video_file = filedialog.askopenfilename(filetypes=[("MP4 files", "*.mp4")])
    if not video_file:
        messagebox.showwarning("Warning", "No video selected")
        return

    # Create temp directory
    temp_dir = "temp_frames"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)

    # Extract frames from video
    cap = cv2.VideoCapture(video_file)
    frame_count = 0
    saved_faces = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % 10 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                face = frame[y:y+h, x:x+w]
                resized = cv2.resize(face, (64, 64))
                cv2.imwrite(f"{temp_dir}/face_{saved_faces}.jpg", resized)
                saved_faces += 1
        frame_count += 1
    cap.release()

    if saved_faces == 0:
        messagebox.showerror("Result", "No face detected in video")
        return

    # Predict on all faces
    predictions = []
    for i in range(saved_faces):
        img = cv2.imread(f"{temp_dir}/face_{i}.jpg")
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        pred = loaded_model.predict(img)
        predictions.append(np.argmax(pred))

    # Majority voting
    fake_count = predictions.count(0)
    real_count = predictions.count(1)
    result = "FAKE" if fake_count > real_count else "REAL"
    messagebox.showinfo("Prediction Result", f"The video is predicted as: {result}")

# Optional: Audio classification placeholder (MP3)
def classify_audio():
    file_path = filedialog.askopenfilename(filetypes=[("Audio files", "*.mp3")])
    if not file_path:
        messagebox.showwarning("Warning", "No audio selected")
        return
    messagebox.showinfo("Audio Classification", "Audio classification model not implemented yet.")

# Add these buttons to your interface (after the last button)
videobutton = Button(main, text="Upload & Detect Video", command=classify_video)
videobutton.place(x=200, y=300)
videobutton.config(font=font1)

audiobutton = Button(main, text="Upload & Detect Audio (MP3)", command=classify_audio)
audiobutton.place(x=200, y=350)
audiobutton.config(font=font1)
