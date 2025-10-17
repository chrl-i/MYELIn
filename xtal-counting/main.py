# crystal_counting_pipeline_numbered.py
# Adds numbering overlay for each detected crystal on the final image

import os
import numpy as np
import SimpleITK as sitk
import skimage
from skimage import io, filters, morphology, exposure, util, measure
from skimage.segmentation import clear_border
import skfuzzy as fuzz
import cv2
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

params = {
    "n4_shrink_factor": 2,
    "n4_iterations": [50,50,30,20],
    "tile_size": 128,
    "tile_overlap": 32,
    "fcm_clusters": 2,
    "fcm_m": 2.0,
    "fcm_error": 1e-5,
    "fcm_maxiter": 200,
    "min_crystal_area_px": 20,
    "max_crystal_area_px": 20000,
    "fill_holes_size": 20,
    "median_filter_radius": 1,
    "adaptive_filter_disk": 3,
    "debug_plot": True
}

def read_image(path):
    img = io.imread(path)
    if img.ndim == 3:
        img = skimage.color.rgb2gray(img)
    img = util.img_as_float(img)
    return img

def n4_bias_correction(np_img, shrink_factor=2, iterations=None):
    arr = (np_img * 65535).astype(np.uint16)
    sitk_img = sitk.GetImageFromArray(arr)
    sitk_img = sitk.Cast(sitk_img, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(sitk_img, 0, 1, 200)
    if shrink_factor > 1:
        sitk_shrunk = sitk.Shrink(sitk_img, [shrink_factor]*sitk_img.GetDimension())
        mask_shrunk = sitk.Shrink(mask, [shrink_factor]*sitk_img.GetDimension())
    else:
        sitk_shrunk = sitk_img
        mask_shrunk = mask
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    if iterations is not None:
        corrector.SetMaximumNumberOfIterations(iterations)
    corrected = corrector.Execute(sitk_shrunk, mask_shrunk)
    log_bias = corrector.GetLogBiasFieldAsImage(sitk_img)
    corrected_full = sitk_img / sitk.Exp(log_bias)
    corrected_np = sitk.GetArrayFromImage(corrected_full).astype(np.float32)
    corrected_np = corrected_np - corrected_np.min()
    if corrected_np.max() > 0:
        corrected_np = corrected_np / corrected_np.max()
    return corrected_np

def morphological_bias_map(np_img, selem_radius=50):
    from skimage.morphology import disk, opening
    selem = disk(selem_radius)
    opened = opening(np_img, selem)
    bias_map = filters.gaussian(opened, sigma=selem_radius/2.0)
    return bias_map

def localized_fcm(np_img, tile_size=128, overlap=32, c=2, m=2.0, error=1e-5, maxiter=200):
    h, w = np_img.shape
    vote_map = np.zeros((h,w), dtype=np.float32)
    count_map = np.zeros((h,w), dtype=np.int32)
    step = tile_size - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1 = min(y + tile_size, h)
            x1 = min(x + tile_size, w)
            tile = np_img[y:y1, x:x1]
            if tile.size < 64:
                continue
            tile_proc = filters.rank.median(util.img_as_ubyte(tile), morphology.disk(params["median_filter_radius"]))
            tile_proc = exposure.equalize_adapthist(tile_proc, clip_limit=0.03)
            data = tile_proc.reshape(1, -1).astype(np.float64)
            try:
                cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
                    data, c=c, m=m, error=error, maxiter=maxiter, init=None
                )
            except Exception:
                thresh = filters.threshold_otsu(tile)
                mask = (tile > thresh).astype(np.float32)
                vote_map[y:y1, x:x1] += mask
                count_map[y:y1, x:x1] += 1
                continue
            crystal_cluster = np.argmax(cntr[:, 0])
            membership = u[crystal_cluster].reshape(tile.shape)
            vote_map[y:y1, x:x1] += membership
            count_map[y:y1, x:x1] += 1
    norm = np.where(count_map == 0, 1, count_map)
    avg_vote = vote_map / norm
    seg = (avg_vote > 0.5).astype(np.uint8)
    return seg, avg_vote

def postprocess_and_count(seg_mask, min_area=20, max_area=20000, fill_holes_size=20):
    seg = clear_border(seg_mask)
    seg = morphology.remove_small_holes(seg.astype(bool), area_threshold=fill_holes_size)
    seg = morphology.remove_small_objects(seg.astype(bool), min_size=min_area)
    labeled = measure.label(seg)
    props = measure.regionprops(labeled)
    filtered_labels = np.zeros_like(labeled)
    kept_props = []
    lab = 1
    for p in props:
        if p.area < min_area or p.area > max_area:
            continue
        filtered_labels[labeled == p.label] = lab
        kept_props.append(p)
        lab += 1
    centers = [p.centroid for p in kept_props]
    areas = [p.area for p in kept_props]
    return filtered_labels, centers, areas, kept_props

def run_pipeline(input_path, out_prefix="out", params=params):
    img = read_image(input_path)
    bias_map = morphological_bias_map(img, selem_radius=40)
    img_flat = img - bias_map
    img_flat = np.clip(img_flat, 0, 1)
    corrected = n4_bias_correction(img_flat, shrink_factor=params["n4_shrink_factor"], iterations=params["n4_iterations"])
    median = filters.median(corrected, morphology.disk(params["adaptive_filter_disk"]))
    bilateral = cv2.bilateralFilter(util.img_as_ubyte(median), d=9, sigmaColor=75, sigmaSpace=75)
    img_for_seg = exposure.equalize_adapthist(bilateral, clip_limit=0.03)
    img_for_seg = util.img_as_float(img_for_seg)
    seg, vote = localized_fcm(img_for_seg,
                              tile_size=params["tile_size"],
                              overlap=params["tile_overlap"],
                              c=params["fcm_clusters"],
                              m=params["fcm_m"],
                              error=params["fcm_error"],
                              maxiter=params["fcm_maxiter"])
    filtered_labels, centers, areas, props = postprocess_and_count(seg,
                                                                 min_area=params["min_crystal_area_px"],
                                                                 max_area=params["max_crystal_area_px"],
                                                                 fill_holes_size=params["fill_holes_size"])
    # Overlay with numbering
    overlay = skimage.color.gray2rgb(util.img_as_ubyte(img))
    for idx, p in enumerate(props, start=1):
        (y0, x0, y1, x1) = p.bbox
        cy, cx = p.centroid
        cv2.rectangle(overlay, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 0), 1)
        cv2.putText(overlay, f"{idx}", (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 50, 50), 1, cv2.LINE_AA)

    io.imsave(f"{out_prefix}_label_overlay.png", overlay)
    print(f"✅ Saved: {out_prefix}_label_overlay.png")
    print(f"Detected {len(props)} crystals.")
    return {"count": len(props), "sizes_px": areas, "centroids": centers}

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python crystal_counting_pipeline_numbered.py input_image")
        sys.exit(1)
    input_path = sys.argv[1]
    res = run_pipeline(input_path)
    print("Total crystals:", res["count"])
