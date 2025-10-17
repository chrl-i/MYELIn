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

def rolling_ball_background(img, radius=50):
    """
    Rolling ball background subtraction - more robust than morphological opening
    """
    from skimage.morphology import ball, disk
    from scipy.ndimage import grey_opening
    
    # Use 2D rolling ball (disk)
    selem = disk(radius)
    background = grey_opening(img, footprint=selem)
    
    # Subtract and normalize
    corrected = img - background
    corrected = np.clip(corrected, 0, None)
    
    # Robust normalization (percentile-based to handle outliers)
    p2, p98 = np.percentile(corrected, (2, 98))
    if p98 > p2:
        corrected = (corrected - p2) / (p98 - p2)
        corrected = np.clip(corrected, 0, 1)
    
    return corrected, background

def multiscale_enhancement(img):
    """
    Multi-scale enhancement to detect crystals of varying sizes
    """
    # Convert to uint8 for rank filters
    img8 = util.img_as_ubyte(img)
    
    # Multiple scales
    responses = []
    
    # Scale 1: Small details (median filter)
    med1 = filters.rank.median(img8, morphology.disk(1))
    responses.append(util.img_as_float(med1))
    
    # Scale 2: Medium details
    med2 = filters.rank.median(img8, morphology.disk(2))
    responses.append(util.img_as_float(med2))
    
    # Scale 3: Larger structures
    med3 = filters.rank.median(img8, morphology.disk(3))
    responses.append(util.img_as_float(med3))
    
    # Combine scales (weighted average favoring finer details)
    enhanced = 0.5 * responses[0] + 0.3 * responses[1] + 0.2 * responses[2]
    
    # Gentle CLAHE
    enhanced = exposure.equalize_adapthist(enhanced, clip_limit=0.015)
    
    return enhanced

def improved_fcm_segmentation(img, tile_size=96, overlap=48):
    """
    Completely redesigned FCM with better tiling strategy
    """
    h, w = img.shape
    
    # Initialize accumulation maps
    crystal_vote = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    
    step = tile_size - overlap
    
    for y in range(0, h - tile_size + 1, step):
        for x in range(0, w - tile_size + 1, step):
            y1 = min(y + tile_size, h)
            x1 = min(x + tile_size, w)
            tile = img[y:y1, x:x1]
            
            # Skip very uniform tiles
            if tile.std() < 0.02:
                continue
            
            # Prepare data for FCM
            data = tile.flatten().reshape(1, -1).astype(np.float64)
            
            try:
                # Use 2 clusters: background vs crystals
                cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
                    data, c=2, m=1.5, error=1e-6, maxiter=300
                )
                
                # Identify crystal cluster (brighter one)
                bright_idx = int(np.argmax(cntr[:, 0]))
                membership = u[bright_idx].reshape(tile.shape)
                
                # Create spatial weighting (Gaussian to reduce edge effects)
                yy, xx = np.ogrid[0:tile.shape[0], 0:tile.shape[1]]
                cy, cx = tile.shape[0] / 2, tile.shape[1] / 2
                sigma = tile_size / 3.5
                spatial_weight = np.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * sigma**2))
                
                # Accumulate weighted votes
                weighted_membership = membership * spatial_weight
                crystal_vote[y:y1, x:x1] += weighted_membership
                weight_sum[y:y1, x:x1] += spatial_weight
                
            except:
                continue
    
    # Normalize by accumulated weights
    weight_sum = np.maximum(weight_sum, 1e-8)
    vote_map = crystal_vote / weight_sum
    
    return vote_map

def multi_threshold_segmentation(vote_map, img_enhanced):
    """
    Multi-level thresholding combining global and local methods
    """
    # Method 1: Otsu on vote map
    try:
        thresh_otsu = filters.threshold_otsu(vote_map)
    except:
        thresh_otsu = 0.4
    
    # Method 2: Local thresholding
    local_thresh = filters.threshold_local(vote_map, block_size=51, offset=-0.05)
    
    # Method 3: Multi-Otsu (3 levels) to separate background, weak crystals, strong crystals
    try:
        thresholds_multi = filters.threshold_multiotsu(vote_map, classes=3)
        thresh_multi = thresholds_multi[0]  # Use lower threshold
    except:
        thresh_multi = thresh_otsu
    
    # Combine thresholds adaptively
    mask_otsu = vote_map > thresh_otsu
    mask_local = vote_map > local_thresh
    mask_multi = vote_map > thresh_multi
    
    # Union of Otsu and multi-Otsu, intersected with local for noise reduction
    mask_combined = (mask_otsu | mask_multi) & mask_local
    
    # Additional mask based on original enhanced image (for very clear crystals)
    try:
        img_thresh = filters.threshold_otsu(img_enhanced)
        mask_img = img_enhanced > (img_thresh * 0.85)  # Slightly lower threshold
    except:
        mask_img = np.zeros_like(mask_combined)
    
    # Final mask: combine FCM results with image-based detection
    final_mask = mask_combined | mask_img
    
    return final_mask.astype(np.uint8), thresh_otsu

def advanced_postprocessing(mask, dist_map, img_enhanced, minA=10, maxA=8000):
    """
    Improved post-processing with better crystal separation
    """
    # Clean up mask
    mask = clear_border(mask)
    mask = morphology.binary_opening(mask, morphology.disk(1))
    mask = morphology.remove_small_holes(mask, area_threshold=25)
    mask = morphology.remove_small_objects(mask, min_size=minA)
    
    # Distance transform
    dist = ndi.distance_transform_edt(mask)
    
    # Find seeds for watershed using multiple methods
    # Method 1: h-maxima with adaptive h
    h_val = max(0.2 * dist.max(), 0.5)
    local_max1 = morphology.h_maxima(dist, h=h_val)
    
    # Method 2: Peak local max as backup
    from skimage.feature import peak_local_max
    coords = peak_local_max(dist, min_distance=4, threshold_abs=0.1*dist.max(), 
                            exclude_border=False)
    local_max2 = np.zeros_like(dist, dtype=bool)
    if len(coords) > 0:
        local_max2[coords[:, 0], coords[:, 1]] = True
    
    # Combine seed detection methods
    local_max = local_max1 | local_max2
    
    # If still no seeds, be more aggressive
    if local_max.sum() == 0:
        coords = peak_local_max(dist, min_distance=3, threshold_abs=0.05*dist.max())
        if len(coords) > 0:
            local_max[coords[:, 0], coords[:, 1]] = True
    
    # Label seeds
    markers = measure.label(local_max)
    
    # Watershed with compactness for better separation
    from skimage.segmentation import watershed
    labels = watershed(-dist, markers, mask=mask, compactness=0.01)
    
    # Extract and filter regions
    props = measure.regionprops(labels, intensity_image=img_enhanced)
    
    final_labels = np.zeros_like(labels)
    kept = []
    lab = 1
    
    for p in props:
        # Size filter
        if p.area < minA or p.area > maxA:
            continue
        
        # Shape filters for quality control
        if p.area > 100:  # Only check shape for larger objects
            # Eccentricity: reject very elongated objects (likely artifacts)
            if p.eccentricity > 0.97:
                continue
            
            # Solidity: reject very irregular shapes
            if p.solidity < 0.6:
                continue
        
        # Intensity filter: crystals should be relatively bright
        if p.mean_intensity < 0.3:  # Very dark objects are likely noise
            continue
        
        # Accept this crystal
        final_labels[labels == p.label] = lab
        kept.append(p)
        lab += 1
    
    return mask, final_labels, kept


# ---------- Full pipeline ----------
def run_pipeline_steps(path):
    base = os.path.splitext(os.path.basename(path))[0]
    outdir = f"{base}_optimized"
    ensure_dir(outdir)
    
    # Step 1: Load image
    img = read_gray(path)
    io.imsave(f"{outdir}/01_original.png", util.img_as_ubyte(img))
    
    # Step 2: Rolling ball background subtraction
    corrected, background = rolling_ball_background(img, radius=50)
    io.imsave(f"{outdir}/02_background.png", util.img_as_ubyte(background))
    io.imsave(f"{outdir}/03_background_corrected.png", util.img_as_ubyte(corrected))
    
    # Step 3: Multi-scale enhancement
    enhanced = multiscale_enhancement(corrected)
    io.imsave(f"{outdir}/04_multiscale_enhanced.png", util.img_as_ubyte(enhanced))
    
    # Step 4: Improved FCM segmentation
    vote_map = improved_fcm_segmentation(enhanced, tile_size=96, overlap=48)
    
    plt.figure(figsize=(8, 6))
    plt.imshow(vote_map, cmap="viridis")
    plt.colorbar(label="Crystal Probability")
    plt.title("FCM Vote Map")
    plt.axis("off")
    plt.savefig(f"{outdir}/05_fcm_vote_map.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    # Step 5: Multi-threshold segmentation
    mask, thresh_val = multi_threshold_segmentation(vote_map, enhanced)
    io.imsave(f"{outdir}/06_binary_mask.png", util.img_as_ubyte(mask))
    
    # Step 6: Distance map for visualization
    dist_map = ndi.distance_transform_edt(mask)
    plt.figure(figsize=(8, 6))
    plt.imshow(dist_map, cmap="hot")
    plt.colorbar(label="Distance")
    plt.title("Distance Transform")
    plt.axis("off")
    plt.savefig(f"{outdir}/07_distance_map.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    # Step 7: Advanced post-processing
    clean_mask, labels, props = advanced_postprocessing(mask, dist_map, enhanced, 
                                                         minA=10, maxA=8000)
    
    # Visualize labeled regions
    label_viz = color.label2rgb(labels, image=img, bg_label=0, alpha=0.3)
    io.imsave(f"{outdir}/08_labeled_regions.png", util.img_as_ubyte(label_viz))
    
    # Step 8: Create detailed overlay
    overlay = color.gray2rgb(util.img_as_ubyte(img))
    rows = []
    
    for i, p in enumerate(props, 1):
        y0, x0, y1, x1 = p.bbox
        cy, cx = p.centroid
        
        # Draw bounding box
        cv2.rectangle(overlay, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 0), 1)
        
        # Draw centroid
        cv2.circle(overlay, (int(cx), int(cy)), 2, (0, 255, 0), -1)
        
        # Draw label
        cv2.putText(overlay, str(i), (int(cx)+3, int(cy)-3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.25, (255, 50, 50), 1, cv2.LINE_AA)
        
        rows.append({
            "id": i,
            "centroid_x": cx,
            "centroid_y": cy,
            "area_px": p.area,
            "mean_intensity": p.mean_intensity,
            "eccentricity": p.eccentricity,
            "solidity": p.solidity,
            "perimeter": p.perimeter
        })
    
    io.imsave(f"{outdir}/09_final_overlay.png", overlay)
    
    # Step 9: Save data and statistics
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(f"{outdir}/crystals_data.csv", index=False)
        
        # Create comprehensive statistics plot
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Size histogram
        axes[0, 0].hist(df["area_px"], bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel("Area (px²)")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].set_title(f"Size Distribution (n={len(df)})")
        axes[0, 0].axvline(df["area_px"].median(), color='r', linestyle='--', 
                          label=f'Median={df["area_px"].median():.0f}')
        axes[0, 0].legend()
        
        # Size vs Intensity
        axes[0, 1].scatter(df["area_px"], df["mean_intensity"], alpha=0.6, s=20)
        axes[0, 1].set_xlabel("Area (px²)")
        axes[0, 1].set_ylabel("Mean Intensity")
        axes[0, 1].set_title("Size vs Brightness")
        
        # Eccentricity distribution
        axes[1, 0].hist(df["eccentricity"], bins=20, edgecolor='black', alpha=0.7, color='green')
        axes[1, 0].set_xlabel("Eccentricity")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].set_title("Shape Distribution")
        
        # Solidity distribution
        axes[1, 1].hist(df["solidity"], bins=20, edgecolor='black', alpha=0.7, color='orange')
        axes[1, 1].set_xlabel("Solidity")
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].set_title("Compactness Distribution")
        
        plt.tight_layout()
        plt.savefig(f"{outdir}/10_comprehensive_stats.png", dpi=150)
        plt.close()
    
    stats = {
        "count": len(rows),
        "mean_area": np.mean([r["area_px"] for r in rows]) if rows else 0,
        "median_area": np.median([r["area_px"] for r in rows]) if rows else 0,
        "std_area": np.std([r["area_px"] for r in rows]) if rows else 0,
        "min_area": np.min([r["area_px"] for r in rows]) if rows else 0,
        "max_area": np.max([r["area_px"] for r in rows]) if rows else 0
    }
    
    return outdir, stats


# ---------- Tkinter GUI ----------
class CrystalApp:
    def __init__(self, root):
        self.root = root
        root.title("Crystal Counting – Optimized Algorithm")
        root.geometry("1200x700")
        root.configure(bg="#f6f6f6")

        # Left frame
        left = tk.Frame(root, width=320, bg="#fafafa", bd=2, relief="ridge")
        left.pack(side="left", fill="y")
        tk.Label(left, text="🔬 Crystal Analyzer Pro",
                font=("Arial", 15, "bold"), bg="#fafafa").pack(pady=10)
        tk.Button(left, text="Select Image", command=self.choose, font=("Arial", 11),
                 bg="#2196F3", fg="white", padx=20, pady=5).pack(pady=10)
        self.info = tk.Text(left, width=38, height=28, bg="#fafafa", font=("Courier", 9))
        self.info.pack(padx=10, pady=5)
        self.info.insert("end", "Load an image to begin analysis...\n\n")
        self.info.insert("end", "Algorithm Features:\n")
        self.info.insert("end", "• Rolling ball background\n")
        self.info.insert("end", "• Multi-scale enhancement\n")
        self.info.insert("end", "• Optimized FCM clustering\n")
        self.info.insert("end", "• Multi-threshold segmentation\n")
        self.info.insert("end", "• Advanced post-processing\n")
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
        f = filedialog.askopenfilename(title="Select Crystal Image",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.tif;*.tiff"), ("All", "*.*")])
        if not f: return
        self._clear_images()
        self._write_info("⏳ Processing image...\nThis may take 30-60 seconds.\n")
        self.root.update()
        try:
            folder, stats = run_pipeline_steps(f)
            info_text = f"✅ Analysis Complete!\n\n"
            info_text += f"Results folder: {folder}\n\n"
            info_text += f"═══ STATISTICS ═══\n"
            info_text += f"Total crystals : {stats['count']}\n"
            info_text += f"Mean area      : {stats['mean_area']:.1f} px²\n"
            info_text += f"Median area    : {stats['median_area']:.1f} px²\n"
            info_text += f"Std dev        : {stats['std_area']:.1f} px²\n"
            info_text += f"Size range     : {stats['min_area']:.0f} - {stats['max_area']:.0f} px²\n"
            self._write_info(info_text)
            self._load_images(folder)
        except Exception as e:
            import traceback
            messagebox.showerror("Error", f"{str(e)}\n\n{traceback.format_exc()}")
            self._write_info(f"❌ Error: {str(e)}\n")

    def _load_images(self, folder):
        labels = [
            "① Original Image",
            "② Background Estimate", 
            "③ Background Corrected",
            "④ Multi-scale Enhanced",
            "⑤ FCM Vote Map",
            "⑥ Binary Mask",
            "⑦ Distance Transform",
            "⑧ Labeled Regions",
            "⑨ Final Overlay",
            "⑩ Comprehensive Statistics"
        ]
        files = [
            "01_original.png",
            "02_background.png",
            "03_background_corrected.png",
            "04_multiscale_enhanced.png",
            "05_fcm_vote_map.png",
            "06_binary_mask.png",
            "07_distance_map.png",
            "08_labeled_regions.png",
            "09_final_overlay.png",
            "10_comprehensive_stats.png"
        ]
        
        for lbl, f in zip(labels, files):
            path = os.path.join(folder, f)
            if not os.path.exists(path): continue
            img = Image.open(path)
            img.thumbnail((850, 450))
            tkimg = ImageTk.PhotoImage(img)
            frame = tk.Frame(self.scroll_frame, bg="#ffffff", padx=5, pady=5, relief="solid", bd=1)
            frame.pack(anchor="n", fill="x", padx=10, pady=5)
            tk.Label(frame, text=lbl, font=("Arial", 11, "bold"), bg="#ffffff", 
                    fg="#1976D2").pack(anchor="w", padx=5, pady=2)
            lbl_img = tk.Label(frame, image=tkimg, bg="#ffffff")
            lbl_img.image = tkimg
            lbl_img.pack(anchor="w", padx=5, pady=5)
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