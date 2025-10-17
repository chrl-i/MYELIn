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

def morphological_bias_map(img, radius=40):
    from skimage.morphology import disk, opening
    selem = disk(radius)
    opened = opening(img, selem)
    return filters.gaussian(opened, sigma=max(1, radius/2))

def n4_correction(img, iters=[30,30,20,10]):
    if not HAS_SITK: return img
    arr = (img*65535).astype("uint16")
    sitk_img = sitk.Cast(sitk.GetImageFromArray(arr), sitk.sitkFloat32)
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


# ---------- Full pipeline ----------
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

    stats={"count":len(rows),
           "mean_area":np.mean([r["area_px"] for r in rows]) if rows else 0,
           "median_area":np.median([r["area_px"] for r in rows]) if rows else 0}
    return outdir,stats


# ---------- Tkinter GUI ----------
class CrystalApp:
    def __init__(self,root):
        self.root=root
        root.title("Crystal Counting – Diagnostic View")
        root.geometry("1200x700")
        root.configure(bg="#f6f6f6")

        # Left frame (controls + data)
        left=tk.Frame(root,width=300,bg="#fafafa",bd=2,relief="ridge")
        left.pack(side="left",fill="y")
        tk.Label(left,text="🧊 Crystal Diagnostic Tool",
                 font=("Arial",16,"bold"),bg="#fafafa").pack(pady=10)
        tk.Button(left,text="Select Image",command=self.choose,font=("Arial",12),
                  bg="#4CAF50",fg="white").pack(pady=10)
        self.info=tk.Text(left,width=35,height=25,bg="#fafafa",font=("Courier",10))
        self.info.pack(padx=10,pady=5)
        self.info.insert("end","Results will appear here...\n")
        self.info.config(state="disabled")

        # Right frame (scrollable images)
        right=tk.Frame(root,bg="#eaeaea"); right.pack(side="right",fill="both",expand=True)
        canvas=tk.Canvas(right,bg="#eaeaea"); scrollbar=tk.Scrollbar(right,orient="vertical",command=canvas.yview)
        self.scroll_frame=tk.Frame(canvas,bg="#eaeaea")
        self.scroll_frame.bind("<Configure>",lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0,0),window=self.scroll_frame,anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left",fill="both",expand=True); scrollbar.pack(side="right",fill="y")
        self.image_labels=[]

    def choose(self):
        f=filedialog.askopenfilename(title="Select Image",
            filetypes=[("Images","*.png;*.jpg;*.jpeg;*.tif;*.tiff"),("All","*.*")])
        if not f: return
        self._clear_images()
        self._write_info("Processing... please wait\n")
        self.root.update()
        try:
            folder,stats=run_pipeline_steps(f)
            self._write_info(f"✅ Results saved to {folder}\n\n"
                             f"Total crystals : {stats['count']}\n"
                             f"Mean area(px²) : {stats['mean_area']:.1f}\n"
                             f"Median area(px²): {stats['median_area']:.1f}\n")
            self._load_images(folder)
        except Exception as e:
            messagebox.showerror("Error",str(e))
            self._write_info("❌ Error during processing\n")

    def _load_images(self,folder):
        labels=[
            "(a) Original","(b) Bias Map","(c) Bias-Corrected","(d) N4-Corrected",
            "(e) Adaptive Filtered","(f) FCM Vote Map","(g) Binary Segmentation",
            "(h) Labeled Overlay","(i) Size Histogram"
        ]
        files=[
            "01_original.png","02_bias_map.png","03_bias_corrected.png",
            "03b_n4_corrected.png","04_adaptive_filtered.png","05_vote_map.png",
            "06_binary_seg.png","07_labeled_overlay.png","08_size_histogram.png"
        ]
        for lbl,f in zip(labels,files):
            path=os.path.join(folder,f)
            if not os.path.exists(path): continue
            img=Image.open(path); img.thumbnail((800,400))
            tkimg=ImageTk.PhotoImage(img)
            frame=tk.Frame(self.scroll_frame,bg="#eaeaea",padx=10,pady=5)
            frame.pack(anchor="n",fill="x")
            tk.Label(frame,text=lbl,font=("Arial",12,"bold"),bg="#eaeaea").pack(anchor="w")
            lbl_img=tk.Label(frame,image=tkimg,bg="#eaeaea")
            lbl_img.image=tkimg
            lbl_img.pack(anchor="w")
            self.image_labels.append(lbl_img)

    def _clear_images(self):
        for l in self.image_labels: l.destroy()
        self.image_labels.clear()

    def _write_info(self,text):
        self.info.config(state="normal")
        self.info.delete("1.0","end")
        self.info.insert("end",text)
        self.info.config(state="disabled")


if __name__=="__main__":
    root=tk.Tk()
    app=CrystalApp(root)
    root.mainloop()
