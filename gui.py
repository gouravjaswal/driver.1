import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

model = tf.keras.applications.MobileNetV2(weights="imagenet")

app = tk.Tk()
app.title("Vehicle Image Detector")
app.geometry("520x600")
app.resizable(False, False)

image_label = tk.Label(app)
image_label.pack(pady=20)

result_label = tk.Label(app, text="Upload an image", font=("Times New Roman", 18, "bold"))
result_label.pack(pady=10)

# vehicle labels 
VEHICLE_LABELS = {
    "sports_car", "pickup", "truck",
    "bus", "minivan", "limousine",
    "motorcycle", "bike", "scooter", "moped"
    "trailer", "ambulance", "car"
}

CONFIDENCE_THRESHOLD = 0.25  

def detect_vehicle(image_path):
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    img_array = np.array(img)

    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array, verbose=0)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=5)

    for _, label, prob in decoded[0]:
        if label.lower() in VEHICLE_LABELS and prob >= CONFIDENCE_THRESHOLD:
            return True, label, prob

    
    return False, decoded[0][0][1], decoded[0][0][2]

def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )
    if not file_path:
        return

    img = Image.open(file_path).resize((300, 300))
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk

    is_vehicle, label, confidence = detect_vehicle(file_path)

    if is_vehicle:
        result_label.config(
            text=f"Vehicle Detected\n{label} ({confidence:.2f})",
            fg="green"
        )
    else:
        result_label.config(
            text=f" Not a Vehicle\n{label} ({confidence:.2f})",
            fg="red"
        )

upload_btn = tk.Button(
    app,
    text="Upload Image",
    font=("Arial", 14),
    command=upload_image,
    bg="blue",
    fg="white",
    width=18
)
upload_btn.pack(pady=20)

app.mainloop()