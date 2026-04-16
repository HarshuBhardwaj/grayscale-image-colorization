import cv2 as cv
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

PROTO = "colorization_deploy_v2.prototxt"
MODEL = "colorization_release_v2.caffemodel"
POINTS = "pts_in_hull.npy"


pts_in_hull = np.load(POINTS)
net = cv.dnn.readNetFromCaffe(PROTO, MODEL)
class8 = net.getLayerId('class8_ab')
conv8 = net.getLayerId('conv8_313_rh')

pts = pts_in_hull.transpose().reshape(2, 313, 1, 1)
net.getLayer(class8).blobs = [pts.astype(np.float32)]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype=np.float32)]


colorized_img = None


def colorize_image(img_path):
    global colorized_img
    img = cv.imread(img_path)
    if img is None:
        messagebox.showerror("Error", "Could not load the selected image.")
        return None

    img_rgb = (img[:, :, [2, 1, 0]] / 255.0).astype(np.float32)
    img_lab = cv.cvtColor(img_rgb, cv.COLOR_RGB2Lab)
    l_channel = img_lab[:, :, 0]

    
    input_width, input_height = 224, 224
    resized_l = cv.resize(l_channel, (input_width, input_height))
    resized_l -= 50  

    blob = cv.dnn.blobFromImage(resized_l)
    net.setInput(blob)
    ab_dec = net.forward()[0, :, :, :].transpose((1, 2, 0))


    ab_dec_us = cv.resize(ab_dec, (img.shape[1], img.shape[0]))
    lab_out = np.concatenate((l_channel[:, :, np.newaxis], ab_dec_us), axis=2)

    bgr_out = cv.cvtColor(lab_out.astype(np.float32), cv.COLOR_Lab2BGR)
    bgr_out = np.clip(bgr_out, 0, 1)
    colorized_img = (255 * bgr_out).astype(np.uint8)
    return colorized_img


def open_image():
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )
    if not file_path:
        return

    result = colorize_image(file_path)
    if result is not None:
        display_image(result)


def save_image():
    global colorized_img
    if colorized_img is None:
        messagebox.showwarning("Warning", "No image to save. Please load an image first.")
        return

    save_path = filedialog.asksaveasfilename(
        defaultextension=".jpg",
        filetypes=[("JPEG files", "*.jpg"), ("PNG files", "*.png"), ("All files", "*.*")]
    )
    if save_path:
        cv.imwrite(save_path, colorized_img)
        messagebox.showinfo("Success", f"Image saved at {save_path}")


def display_image(img):
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_pil.thumbnail((500, 500))
    img_tk = ImageTk.PhotoImage(img_pil)

    image_label.config(image=img_tk)
    image_label.image = img_tk

                                                                

root = tk.Tk()
root.title("Image Colorizer")

frame = tk.Frame(root)
frame.pack(pady=10)

open_btn = tk.Button(frame, text="Open Image", command=open_image, width=20)
open_btn.grid(row=0, column=0, padx=10)

save_btn = tk.Button(frame, text="Save As", command=save_image, width=20)
save_btn.grid(row=0, column=1, padx=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

root.mainloop()
