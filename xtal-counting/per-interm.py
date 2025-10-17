import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np, os, cv2, pandas as pd
from skimage import io, filters, morphology, exposure, util, measure, color
from skimage.segmentation import clear_border
import skfuzzy as fuzz
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

# Try SimpleITK
try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False

# ---------- Core processing utilities ----------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

def read_gray(path):
    img = io.imread(path)
    if img.ndim == 3: img = color.rgb2gray(img)
    return util.img_as_float(img)

def morphological_bias_map(img, radius=40):
    from skimage.morphology import disk, opening
    selem = disk(radius)
    opened = opening(img, selem)
    return filters.gaussian(opened, sigma=max(1, radius/2))

def n4_correction(img, iters=[30,30,20,10]):
    if not HAS_SITK: return img
    arr = (img*65535).astype("uint16")
    sitk_img = sitk.GetImageFromArray(arr)
    sitk_img = sitk.Cast(sitk_img, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(sitk_img, 0, 1, 200)
    corr = sitk.N4BiasFieldCorrectionImageFilter()
    corr.SetMaximumNumberOfIterations(iters)
    out = corr.Execute(sitk_img, mask)
    arr2 = sitk.GetArrayFromImage(out).astype(np.float32)
    arr2 -= arr2.min()
    if arr2.max()>0: arr2 /= arr2.max()
    return arr2

def adaptive_filter(img, r=3):
    img8 = util.img_as_ubyte(img)
    med = filters.rank.median(img8, morphology.disk(r))
    clahe = exposure.equalize_adapthist(med, clip_limit=0.03)
    return util.img_as_float(clahe)

def localized_fcm(img, tile=128, overlap=32):
    h,w = img.shape
    vote = np.zeros((h,w)); cnt=np.zeros((h,w))
    step = tile-overlap
    for y in range(0,h,step):
        for x in range(0,w,step):
            y1=min(y+tile,h); x1=min(x+tile,w)
            t=img[y:y1,x:x1]
            if t.size<64: continue
            data=t.reshape(1,-1).astype(float)
            cntr,u,*_=fuzz.cluster.cmeans(data,c=2,m=2,error=1e-5,maxiter=150)
            cidx=int(np.argmax(cntr[:,0]))
            vote[y:y1,x:x1]+=u[cidx].reshape(t.shape)
            cnt[y:y1,x:x1]+=1
    return vote/np.maximum(cnt,1)

def postprocess(vote,thresh=0.5,minA=20,maxA=20000):
    mask=(vote>thresh).astype(np.uint8)
    mask=clear_border(mask)
    mask=morphology.remove_small_holes(mask,area_threshold=30)
    mask=morphology.remove_small_objects(mask,min_size=minA)
    dist=ndi.distance_transform_edt(mask)
    local_max=morphology.h_maxima(dist,0.5)
    markers=measure.label(local_max)
    from skimage.segmentation import watershed
    lbl=watershed(-dist,markers,mask=mask)
    props=measure.regionprops(lbl)
    out=np.zeros_like(lbl)
    kept=[]
    lab=1
    for p in props:
        if p.area<minA or p.area>maxA: continue
        out[lbl==p.label]=lab
        kept.append(p); lab+=1
    return mask,out,kept

# ---------- Step-by-step pipeline ----------
def run_pipeline_steps(path):
    base=os.path.splitext(os.path.basename(path))[0]
    outdir=f"{base}_steps"; ensure_dir(outdir)
    img=read_gray(path)
    io.imsave(f"{outdir}/01_original.png",util.img_as_ubyte(img))

    bias=morphological_bias_map(img,40)
    io.imsave(f"{outdir}/02_bias_map.png",util.img_as_ubyte(bias))

    corrected=img-bias; corrected=np.clip(corrected,0,None)
    corrected/=corrected.max() if corrected.max()>0 else 1
    io.imsave(f"{outdir}/03_bias_corrected.png",util.img_as_ubyte(corrected))

    if HAS_SITK:
        n4=n4_correction(corrected)
        io.imsave(f"{outdir}/03b_n4_corrected.png",util.img_as_ubyte(n4))
        proc=n4
    else: proc=corrected

    adapt=adaptive_filter(proc,3)
    io.imsave(f"{outdir}/04_adaptive_filtered.png",util.img_as_ubyte(adapt))

    vote=localized_fcm(adapt)
    plt.imshow(vote,cmap="viridis"); plt.axis("off")
    plt.savefig(f"{outdir}/05_vote_map.png",bbox_inches="tight",pad_inches=0); plt.close()

    mask,lbl,props=postprocess(vote)
    io.imsave(f"{outdir}/06_binary_seg.png",util.img_as_ubyte(mask))

    overlay=color.gray2rgb(util.img_as_ubyte(img))
    rows=[]
    for i,p in enumerate(props,1):
        y0,x0,y1,x1=p.bbox; cy,cx=p.centroid
        cv2.rectangle(overlay,(int(x0),int(y0)),(int(x1),int(y1)),(255,0,0),1)
        cv2.putText(overlay,str(i),(int(cx),int(cy)),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,50,50),1,cv2.LINE_AA)
        rows.append({"id":i,"centroid_x":cx,"centroid_y":cy,"area_px":p.area})
    io.imsave(f"{outdir}/07_labeled_overlay.png",overlay)

    if rows:
        plt.hist([r["area_px"] for r in rows],bins=20)
        plt.xlabel("Area(px)"); plt.ylabel("Count")
        plt.savefig(f"{outdir}/08_size_histogram.png"); plt.close()

    pd.DataFrame(rows).to_csv(f"{outdir}/out_crystals.csv",index=False)
    return outdir,len(rows)

# ---------- Tkinter GUI ----------
class CrystalApp:
    def __init__(self,root):
        self.root=root; root.title("Crystal Counting - Stepwise View")
        root.geometry("900x650"); root.configure(bg="#f4f4f4")
        tk.Label(root,text="🧊 Crystal Counting (Step-by-Step)",
                 font=("Arial",18,"bold"),bg="#f4f4f4").pack(pady=10)
        tk.Button(root,text="Select Image",command=self.choose,font=("Arial",12),
                  bg="#4CAF50",fg="white").pack(pady=5)
        self.status=tk.Label(root,text="",bg="#f4f4f4",font=("Arial",12)); self.status.pack(pady=10)
        self.canvas=tk.Label(root,bg="#ddd"); self.canvas.pack(pady=10,expand=True)

    def choose(self):
        f=filedialog.askopenfilename(title="Select Image",filetypes=[("Images","*.png;*.jpg;*.jpeg;*.tif;*.tiff"),("All files","*.*")])
        if not f: return
        self.status.config(text="⏳ Processing… please wait"); self.root.update()
        try:
            folder,count=run_pipeline_steps(f)
            self.status.config(text=f"✅ {count} crystals detected.\nSaved results in {folder}")
            img=Image.open(f"{folder}/07_labeled_overlay.png"); img.thumbnail((800,500))
            self.tkimg=ImageTk.PhotoImage(img); self.canvas.config(image=self.tkimg)
        except Exception as e:
            messagebox.showerror("Error",str(e)); self.status.config(text="❌ Error during processing.")

if __name__=="__main__":
    root=tk.Tk(); CrystalApp(root); root.mainloop()
