from tkinter import *
from tkinter import filedialog, messagebox
import numpy as np
from tensorflow.keras.models import model_from_json
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
import tensorflow.keras as keras
import os
import cv2
import socket
from PIL import Image

main = Tk()
main.title("DEEPFAKE VIDEO DETECTION")
main.geometry("700x550")

filename = ''
loaded_model = None

def upload():
    global filename
    filename = filedialog.askopenfilename(initialdir="test_dataset")
    messagebox.showinfo("File Information", "Image file loaded successfully.")

def upload_video():
    global filename
    filename = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4")])
    messagebox.showinfo("Video File", "MP4 video loaded successfully.")

def generateModel():
    global loaded_model
    if os.path.exists('Model/model.json'):
        with open('Model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            loaded_model = model_from_json(loaded_model_json)
        loaded_model.load_weights("Model/model_weights.h5")
        print(loaded_model.summary())
        messagebox.showinfo("Model", "CNN Model Loaded Successfully!")
    else:
        files = []
        label = []
        for label_name, class_id in [('fake_train_data', 0), ('real_train_data', 1)]:
            folder = f'train_dataset/{label_name}'
            for _, _, imgs in os.walk(folder):
                for img in imgs:
                    if img != 'Thumbs.db':
                        files.append(f"{folder}/{img}")
                        label.append(class_id)

        X, Y = [], []
        for i in range(len(files)):
            img = cv2.imread(files[i])
            img = cv2.resize(img, (64, 64))
            im2arr = np.array(img).reshape(64, 64, 3)
            X.append(im2arr)
            Y.append(label[i])
        
        X = np.asarray(X).astype('float32') / 255
        Y = to_categorical(np.asarray(Y))

        classifier = Sequential()
        classifier.add(keras.layers.Conv2D(32, (3, 3), input_shape=(64, 64, 3), activation='relu'))
        classifier.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))
        classifier.add(keras.layers.Conv2D(32, (3, 3), activation='relu'))
        classifier.add(keras.layers.MaxPooling2D(pool_size=(2, 2)))
        classifier.add(keras.layers.Flatten())
        classifier.add(keras.layers.Dense(128, activation='relu'))
        classifier.add(keras.layers.Dense(2, activation='softmax'))

        classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        classifier.fit(X, Y, batch_size=16, epochs=18, validation_split=0.1, shuffle=True, verbose=2)

        classifier.save_weights('Model/model_weights.h5')
        with open("Model/model.json", "w") as json_file:
            json_file.write(classifier.to_json())
        loaded_model = classifier
        messagebox.showinfo("Training Complete", "Model trained and saved.")

def classify():
    img = cv2.imread(filename)
    img = cv2.resize(img, (64, 64))
    im2arr = np.array(img).reshape(1, 64, 64, 3).astype('float32') / 255
    preds = loaded_model.predict(im2arr)
    prediction = np.argmax(preds)

    msg = 'Photo detected as FAKE' if prediction == 0 else 'Photo detected as REAL'
    img = cv2.resize(cv2.imread(filename), (600, 600))
    cv2.putText(img, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Prediction", img)
    cv2.waitKey(0)

def classify_video():
    if filename == '':
        messagebox.showerror("Error", "Please upload a video first.")
        return

    cap = cv2.VideoCapture(filename)
    if not cap.isOpened():
        messagebox.showerror("Error", "Failed to open video file.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        resized_frame = cv2.resize(frame, (64, 64))
        input_data = np.asarray(resized_frame).astype('float32') / 255.0
        input_data = input_data.reshape(1, 64, 64, 3)

        pred = loaded_model.predict(input_data)
        label = np.argmax(pred)

        if label == 0:
            text = "Video Frame: FAKE"
            color = (0, 0, 255)  # Red
        else:
            text = "Video Frame: REAL"
            color = (0, 255, 0)  # Green

        display_frame = cv2.resize(frame, (640, 480))
        cv2.putText(display_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Fake/Real Video Frame Classification", display_frame)
        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

def runServer():
    host = "127.0.0.1"
    port = 5000
    server_socket = socket.socket()
    server_socket.bind((host, port))
    server_socket.listen(2)
    conn, _ = server_socket.accept()
    data = conn.recv(100000).decode()
    arr = data.split("#")
    width, height = int(arr[0]), int(arr[1])
    im = Image.new("RGB", (width, height))
    pix = im.load()
    for i in range(2, 64):
        pixels = arr[i].split(",")
        for y in range(len(pixels)):
            r, g, b = map(int, pixels[y].split("?"))
            pix[i, y] = (r, g, b)
    im.save("test.png", "PNG")
    img = cv2.imread("test.png")
    img = cv2.resize(img, (64, 64))
    im2arr = np.array(img).reshape(1, 64, 64, 3).astype('float32') / 255
    preds = loaded_model.predict(im2arr)
    prediction = np.argmax(preds)
    msg = 'FAKE' if prediction == 0 else 'REAL'
    conn.send((msg + '\r\n').encode())

# GUI Layout
font_title = ('times', 16, 'bold')
Label(main, text='DEEPFAKE VIDEO DETECTION',
      bg='lavender blush', fg='DarkOrchid1', font=font_title, height=3, width=120).pack()

font_btn = ('times', 14, 'bold')
Button(main, text="Generate Deep Learning Model", command=generateModel, font=font_btn).place(x=200, y=100)
Button(main, text="Upload Test Image", command=upload, font=font_btn).place(x=200, y=150)
Button(main, text="Classify Photo", command=classify, font=font_btn).place(x=200, y=200)
Button(main, text="Run Server to Receive Photo from Android", command=runServer, font=font_btn).place(x=200, y=250)
Button(main, text="Upload & Detect Video", command=lambda:[upload_video(), classify_video()], font=font_btn).place(x=200, y=300)

main.config(bg='light coral')
main.mainloop()
