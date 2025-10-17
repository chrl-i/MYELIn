import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2, os, skimage
from skimage import io, filters, morphology, exposure, util, measure
from skimage.segmentation import clear_border
import SimpleITK as sitk
import skfuzzy as fuzz

# ------------------ Core image processing functions ------------------

def n4_bias_correction(np_img):
    arr = (np_img * 65535).astype(np.uint16)
    sitk_img = sitk.GetImageFromArray(arr)
    sitk_img = sitk.Cast(sitk_img, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(sitk_img, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])
    corrected = corrector.Execute(sitk_img, mask)
    log_bias = corrector.GetLogBiasFieldAsImage(sitk_img)
    corrected_full = sitk_img / sitk.Exp(log_bias)
    corrected_np = sitk.GetArrayFromImage(corrected_full).astype(np.float32)
    corrected_np -= corrected_np.min()
    if corrected_np.max() > 0:
        corrected_np /= corrected_np.max()
    return corrected_np

def localized_fcm(np_img, tile_size=128, overlap=32):
    h, w = np_img.shape
    vote = np.zeros((h, w), dtype=float)
    count = np.zeros((h, w), dtype=int)
    step = tile_size - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1, x1 = min(y + tile_size, h), min(x + tile_size, w)
            tile = np_img[y:y1, x:x1]
            if tile.size < 64: continue
            data = tile.reshape(1, -1).astype(float)
            cntr, u, *_ = fuzz.cluster.cmeans(data, c=2, m=2, error=1e-5, maxiter=200)
            crystal_cluster = np.argmax(cntr[:, 0])
            membership = u[crystal_cluster].reshape(tile.shape)
            vote[y:y1, x:x1] += membership
            count[y:y1, x:x1] += 1
    avg_vote = vote / np.maximum(count, 1)
    return (avg_vote > 0.5).astype(np.uint8)

def postprocess(seg):
    seg = clear_border(seg)
    seg = morphology.remove_small_holes(seg, area_threshold=20)
    seg = morphology.remove_small_objects(seg, min_size=20)
    labeled = measure.label(seg)
    props = measure.regionprops(labeled)
    overlay = skimage.color.gray2rgb(util.img_as_ubyte(seg))
    img_out = np.zeros_like(overlay)
    count = 0
    results = []
    for i, p in enumerate(props, start=1):
        if p.area < 20 or p.area > 20000: continue
        (y0, x0, y1, x1) = p.bbox
        cy, cx = p.centroid
        cv2.rectangle(overlay, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 0), 1)
        cv2.putText(overlay, str(i), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 50, 50), 1, cv2.LINE_AA)
        count += 1
        results.append((i, int(cx), int(cy), int(p.area)))
    return overlay, count, results

def process_image(path):
    img = io.imread(path)
    if img.ndim == 3:
        img = skimage.color.rgb2gray(img)
    img = util.img_as_float(img)
    img = n4_bias_correction(img)
    seg = localized_fcm(img)
    overlay, count, results = postprocess(seg)
    out_path = os.path.splitext(path)[0] + "_overlay.png"
    io.imsave(out_path, overlay)
    return out_path, count

# ------------------ Tkinter GUI ------------------

class CrystalCounterApp:
    def __init__(self, master):
        self.master = master
        master.title("Crystal Counting Tool")
        master.geometry("800x600")
        master.configure(bg="#f3f3f3")

        self.label = tk.Label(master, text="Crystal Counting using Fuzzy C-Means",
                              font=("Arial", 16, "bold"), bg="#f3f3f3")
        self.label.pack(pady=10)

        self.upload_btn = tk.Button(master, text="Select Image",
                                    command=self.upload_image,
                                    font=("Arial", 12), bg="#4CAF50", fg="white",
                                    padx=10, pady=5)
        self.upload_btn.pack(pady=5)

        self.status = tk.Label(master, text="", font=("Arial", 12),
                               bg="#f3f3f3", fg="#333")
        self.status.pack(pady=10)

        self.canvas = tk.Label(master, bg="#ddd")
        self.canvas.pack(pady=10, expand=True)

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.tif;*.tiff")]
        )
        if not file_path:
            return
        self.status.config(text="Processing, please wait...")
        self.master.update()
        try:
            out_path, count = process_image(file_path)
            self.status.config(text=f"✅ Detected {count} crystals.\nSaved as: {os.path.basename(out_path)}")

            img = Image.open(out_path)
            img.thumbnail((700, 500))
            self.tk_img = ImageTk.PhotoImage(img)
            self.canvas.config(image=self.tk_img)
        except Exception as e:
            messagebox.showerror("Error", f"Processing failed:\n{e}")
            self.status.config(text="❌ Error during processing.")

# ------------------ Run App ------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = CrystalCounterApp(root)
    root.mainloop()
