import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np, os, cv2, pandas as pd, matplotlib.pyplot as plt
from skimage import io, filters, morphology, exposure, util, measure, color
from skimage.segmentation import clear_border
import skfuzzy as fuzz
from scipy import ndimage as ndi

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False


# ---------- Core image-processing functions ----------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

def read_gray(path):
    img = io.imread(path)
    if img.ndim == 3: img = color.rgb2gray(img)
    return util.img_as_float(img)

def improved_bias_correction(img, disk_radius=60):
    """
    Enhanced bias field correction with multiple scales
    """
    # Use larger structural element for smoother bias field
    from skimage.morphology import disk, white_tophat
    
    # Create bias field estimate using morphological opening
    selem_large = disk(disk_radius)
    background = morphology.opening(img, selem_large)
    
    # Smooth the bias field to avoid artifacts
    bias_field = filters.gaussian(background, sigma=disk_radius/3)
    
    # Subtract bias and normalize
    corrected = img - bias_field
    corrected = np.clip(corrected, 0, None)
    
    # Normalize to full range
    if corrected.max() > 0:
        corrected = (corrected - corrected.min()) / (corrected.max() - corrected.min())
    
    return corrected, bias_field

def adaptive_enhancement(img):
    """
    Multi-stage adaptive filtering for crystal enhancement
    """
    # Stage 1: Adaptive histogram equalization with gentler clipping
    clahe = exposure.equalize_adapthist(img, clip_limit=0.01)
    
    # Stage 2: Median filter to reduce noise while preserving edges
    img8 = util.img_as_ubyte(clahe)
    median_filtered = filters.rank.median(img8, morphology.disk(2))
    
    # Stage 3: Enhance edges using unsharp mask
    blurred = filters.gaussian(util.img_as_float(median_filtered), sigma=1.0)
    enhanced = util.img_as_float(median_filtered) + 0.5 * (util.img_as_float(median_filtered) - blurred)
    enhanced = np.clip(enhanced, 0, 1)
    
    return enhanced

def localized_fcm_improved(img, tile_size=64, overlap=32, n_clusters=3):
    """
    Improved localized FCM with smaller tiles and 3-way clustering
    """
    h, w = img.shape
    vote = np.zeros((h, w))
    confidence = np.zeros((h, w))
    cnt = np.zeros((h, w))
    
    step = tile_size - overlap
    
    for y in range(0, h - tile_size + 1, step):
        for x in range(0, w - tile_size + 1, step):
            y1 = min(y + tile_size, h)
            x1 = min(x + tile_size, w)
            tile = img[y:y1, x:x1]
            
            if tile.size < 100 or tile.std() < 0.01:
                continue
            
            # Reshape for FCM
            data = tile.reshape(1, -1).astype(float)
            
            try:
                # Use 3 clusters: background, crystals, and bright spots
                cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
                    data, c=n_clusters, m=2, error=1e-5, maxiter=200
                )
                
                # Find the crystal cluster (typically middle intensity)
                sorted_idx = np.argsort(cntr[:, 0])
                crystal_idx = sorted_idx[1] if n_clusters == 3 else sorted_idx[-1]
                
                membership = u[crystal_idx].reshape(tile.shape)
                
                # Apply Gaussian weighting to reduce edge artifacts
                y_coords, x_coords = np.ogrid[0:tile.shape[0], 0:tile.shape[1]]
                center_y, center_x = tile.shape[0] / 2, tile.shape[1] / 2
                
                # Create Gaussian weight (stronger in center, weaker at edges)
                sigma = tile_size / 4
                weight = np.exp(-((y_coords - center_y)**2 + (x_coords - center_x)**2) / (2 * sigma**2))
                
                vote[y:y1, x:x1] += membership * weight
                confidence[y:y1, x:x1] += membership * membership * weight
                cnt[y:y1, x:x1] += weight
                
            except:
                continue
    
    # Avoid division by zero
    cnt = np.maximum(cnt, 1e-6)
    vote_map = vote / cnt
    conf_map = confidence / cnt
    
    return vote_map, conf_map

def adaptive_threshold(vote_map, conf_map):
    """
    Adaptive thresholding based on Otsu and local statistics
    """
    # Global Otsu threshold as baseline
    try:
        global_thresh = filters.threshold_otsu(vote_map)
    except:
        global_thresh = 0.5
    
    # Create adaptive threshold map
    local_mean = filters.gaussian(vote_map, sigma=10)
    local_std = filters.gaussian((vote_map - local_mean)**2, sigma=10)**0.5
    
    # Threshold is lower where confidence is high
    adaptive_thresh = global_thresh - 0.2 * conf_map + 0.1 * local_std
    adaptive_thresh = np.clip(adaptive_thresh, 0.3, 0.7)
    
    # Apply adaptive threshold
    mask = vote_map > adaptive_thresh
    
    return mask.astype(np.uint8), adaptive_thresh

def improved_postprocess(mask, vote_map, minA=15, maxA=5000):
    """
    Enhanced post-processing with better crystal separation
    """
    # Clean up mask
    mask = clear_border(mask)
    mask = morphology.remove_small_holes(mask, area_threshold=20)
    mask = morphology.binary_opening(mask, morphology.disk(1))
    mask = morphology.remove_small_objects(mask, min_size=minA)
    
    # Distance transform for watershed
    dist = ndi.distance_transform_edt(mask)
    
    # Find local maxima more carefully
    # Use smaller h value for better separation
    local_max = morphology.h_maxima(dist, h=0.3 * dist.max())
    
    # If no maxima found, use a different approach
    if local_max.sum() == 0:
        # Use peak_local_max as alternative
        from skimage.feature import peak_local_max
        coordinates = peak_local_max(dist, min_distance=3, threshold_abs=0.2*dist.max())
        local_max = np.zeros_like(dist, dtype=bool)
        if len(coordinates) > 0:
            local_max[coordinates[:, 0], coordinates[:, 1]] = True
    
    markers = measure.label(local_max)
    
    # Watershed segmentation
    from skimage.segmentation import watershed
    labels = watershed(-dist, markers, mask=mask)
    
    # Extract properties and filter
    props = measure.regionprops(labels, intensity_image=vote_map)
    
    final_mask = np.zeros_like(labels)
    kept = []
    lab = 1
    
    for p in props:
        # Filter by area
        if p.area < minA or p.area > maxA:
            continue
        
        # Filter by shape (crystals should be relatively compact)
        if p.area > 50:  # Only check for larger objects
            if p.eccentricity > 0.95:  # Too elongated
                continue
        
        final_mask[labels == p.label] = lab
        kept.append(p)
        lab += 1
    
    return mask, final_mask, kept


# ---------- Full pipeline ----------
def run_pipeline_steps(path):
    base = os.path.splitext(os.path.basename(path))[0]
    outdir = f"{base}_steps"
    ensure_dir(outdir)
    
    # Step 1: Load image
    img = read_gray(path)
    io.imsave(f"{outdir}/01_original.png", util.img_as_ubyte(img))
    
    # Step 2: Improved bias correction
    corrected, bias_field = improved_bias_correction(img, disk_radius=60)
    io.imsave(f"{outdir}/02_bias_map.png", util.img_as_ubyte(bias_field))
    io.imsave(f"{outdir}/03_bias_corrected.png", util.img_as_ubyte(corrected))
    
    # Step 3: Optional N4 correction
    if HAS_SITK:
        n4 = n4_correction(corrected)
        io.imsave(f"{outdir}/03b_n4_corrected.png", util.img_as_ubyte(n4))
        proc = n4
    else:
        proc = corrected
    
    # Step 4: Adaptive enhancement
    enhanced = adaptive_enhancement(proc)
    io.imsave(f"{outdir}/04_adaptive_filtered.png", util.img_as_ubyte(enhanced))
    
    # Step 5: Improved localized FCM
    vote_map, conf_map = localized_fcm_improved(enhanced, tile_size=64, overlap=32)
    
    plt.figure(figsize=(12, 5))
    plt.subplot(121)
    plt.imshow(vote_map, cmap="viridis")
    plt.title("FCM Vote Map")
    plt.axis("off")
    plt.subplot(122)
    plt.imshow(conf_map, cmap="hot")
    plt.title("Confidence Map")
    plt.axis("off")
    plt.savefig(f"{outdir}/05_vote_confidence_maps.png", bbox_inches="tight", pad_inches=0.1)
    plt.close()
    
    # Step 6: Adaptive thresholding
    mask, thresh_map = adaptive_threshold(vote_map, conf_map)
    io.imsave(f"{outdir}/06a_threshold_map.png", util.img_as_ubyte(thresh_map))
    io.imsave(f"{outdir}/06b_binary_mask.png", util.img_as_ubyte(mask))
    
    # Step 7: Improved post-processing
    clean_mask, labels, props = improved_postprocess(mask, vote_map, minA=15, maxA=5000)
    io.imsave(f"{outdir}/07_final_segmentation.png", util.img_as_ubyte(clean_mask))
    
    # Step 8: Create overlay
    overlay = color.gray2rgb(util.img_as_ubyte(img))
    rows = []
    
    for i, p in enumerate(props, 1):
        y0, x0, y1, x1 = p.bbox
        cy, cx = p.centroid
        
        # Draw bounding box
        cv2.rectangle(overlay, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 0), 1)
        
        # Draw centroid and label
        cv2.circle(overlay, (int(cx), int(cy)), 2, (0, 255, 0), -1)
        cv2.putText(overlay, str(i), (int(cx)+3, int(cy)-3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 50, 50), 1, cv2.LINE_AA)
        
        rows.append({
            "id": i,
            "centroid_x": cx,
            "centroid_y": cy,
            "area_px": p.area,
            "mean_intensity": p.mean_intensity,
            "eccentricity": p.eccentricity
        })
    
    io.imsave(f"{outdir}/08_labeled_overlay.png", overlay)
    
    # Step 9: Statistics
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(f"{outdir}/crystals_data.csv", index=False)
        
        # Size histogram
        plt.figure(figsize=(10, 4))
        plt.subplot(121)
        plt.hist(df["area_px"], bins=30, edgecolor='black')
        plt.xlabel("Area (px²)")
        plt.ylabel("Count")
        plt.title("Crystal Size Distribution")
        
        plt.subplot(122)
        plt.scatter(df["area_px"], df["mean_intensity"], alpha=0.6)
        plt.xlabel("Area (px²)")
        plt.ylabel("Mean Intensity")
        plt.title("Size vs Intensity")
        
        plt.tight_layout()
        plt.savefig(f"{outdir}/09_statistics.png")
        plt.close()
    
    stats = {
        "count": len(rows),
        "mean_area": np.mean([r["area_px"] for r in rows]) if rows else 0,
        "median_area": np.median([r["area_px"] for r in rows]) if rows else 0,
        "std_area": np.std([r["area_px"] for r in rows]) if rows else 0
    }
    
    return outdir, stats

def n4_correction(img, iters=[30, 30, 20, 10]):
    if not HAS_SITK: return img
    arr = (img * 65535).astype("uint16")
    sitk_img = sitk.Cast(sitk.GetImageFromArray(arr), sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(sitk_img, 0, 1, 200)
    corr = sitk.N4BiasFieldCorrectionImageFilter()
    corr.SetMaximumNumberOfIterations(iters)
    out = corr.Execute(sitk_img, mask)
    arr2 = sitk.GetArrayFromImage(out).astype(np.float32)
    arr2 -= arr2.min()
    if arr2.max() > 0: arr2 /= arr2.max()
    return arr2


# ---------- Tkinter GUI ----------
class CrystalApp:
    def __init__(self, root):
        self.root = root
        root.title("Crystal Counting – Improved Algorithm")
        root.geometry("1200x700")
        root.configure(bg="#f6f6f6")

        # Left frame
        left = tk.Frame(root, width=300, bg="#fafafa", bd=2, relief="ridge")
        left.pack(side="left", fill="y")
        tk.Label(left, text="🧊 Crystal Analysis Tool",
                font=("Arial", 16, "bold"), bg="#fafafa").pack(pady=10)
        tk.Button(left, text="Select Image", command=self.choose, font=("Arial", 12),
                 bg="#4CAF50", fg="white").pack(pady=10)
        self.info = tk.Text(left, width=35, height=25, bg="#fafafa", font=("Courier", 10))
        self.info.pack(padx=10, pady=5)
        self.info.insert("end", "Results will appear here...\n")
        self.info.config(state="disabled")

        # Right frame
        right = tk.Frame(root, bg="#eaeaea")
        right.pack(side="right", fill="both", expand=True)
        canvas = tk.Canvas(right, bg="#eaeaea")
        scrollbar = tk.Scrollbar(right, orient="vertical", command=canvas.yview)
        self.scroll_frame = tk.Frame(canvas, bg="#eaeaea")
        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.image_labels = []

    def choose(self):
        f = filedialog.askopenfilename(title="Select Image",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.tif;*.tiff"), ("All", "*.*")])
        if not f: return
        self._clear_images()
        self._write_info("Processing... please wait\n")
        self.root.update()
        try:
            folder, stats = run_pipeline_steps(f)
            self._write_info(f"✅ Results saved to {folder}\n\n"
                           f"Total crystals  : {stats['count']}\n"
                           f"Mean area (px²) : {stats['mean_area']:.1f}\n"
                           f"Median area (px²): {stats['median_area']:.1f}\n"
                           f"Std dev area    : {stats['std_area']:.1f}\n")
            self._load_images(folder)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self._write_info(f"❌ Error: {str(e)}\n")

    def _load_images(self, folder):
        labels = [
            "(1) Original", "(2) Bias Map", "(3) Bias-Corrected", "(4) N4-Corrected",
            "(5) Enhanced", "(6) Vote & Confidence Maps", "(7a) Threshold Map",
            "(7b) Binary Mask", "(8) Final Segmentation", "(9) Labeled Overlay",
            "(10) Statistics"
        ]
        files = [
            "01_original.png", "02_bias_map.png", "03_bias_corrected.png",
            "03b_n4_corrected.png", "04_adaptive_filtered.png",
            "05_vote_confidence_maps.png", "06a_threshold_map.png",
            "06b_binary_mask.png", "07_final_segmentation.png",
            "08_labeled_overlay.png", "09_statistics.png"
        ]
        for lbl, f in zip(labels, files):
            path = os.path.join(folder, f)
            if not os.path.exists(path): continue
            img = Image.open(path)
            img.thumbnail((800, 400))
            tkimg = ImageTk.PhotoImage(img)
            frame = tk.Frame(self.scroll_frame, bg="#eaeaea", padx=10, pady=5)
            frame.pack(anchor="n", fill="x")
            tk.Label(frame, text=lbl, font=("Arial", 12, "bold"), bg="#eaeaea").pack(anchor="w")
            lbl_img = tk.Label(frame, image=tkimg, bg="#eaeaea")
            lbl_img.image = tkimg
            lbl_img.pack(anchor="w")
            self.image_labels.append(lbl_img)

    def _clear_images(self):
        for l in self.image_labels: l.destroy()
        self.image_labels.clear()

    def _write_info(self, text):
        self.info.config(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("end", text)
        self.info.config(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    app = CrystalApp(root)
    root.mainloop()