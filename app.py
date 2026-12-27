import spaces  # ZeroGPU: must be imported before torch

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.transforms.v2 import functional as TF

device = "cuda" if torch.cuda.is_available() else "cpu"

weights = models.Wide_ResNet50_2_Weights.DEFAULT
image_transform = weights.transforms()
backbone = models.wide_resnet50_2(weights=weights).eval()
extractor = create_feature_extractor(
    backbone, return_nodes={"layer2": "layer2", "layer3": "layer3"}
).to(device).eval()

models_db = {}
for name in ["bottle", "screw"]:
    saved = torch.load(f"{name}.pt", map_location="cpu")
    models_db[name] = {"bank": saved["bank"].to(device),
                       "threshold": saved["threshold"]}


def extract_patch_embeddings(images):
    feats = extractor(images)
    l2 = F.avg_pool2d(feats["layer2"], 3, stride=1, padding=1)
    l3 = F.avg_pool2d(feats["layer3"], 3, stride=1, padding=1)
    l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear",
                       align_corners=False)
    x = torch.cat([l2, l3], dim=1)
    return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])


def unnormalize(t):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def foreground_mask(t):
    gray = unnormalize(t).mean(axis=2)
    blobs, n = ndimage.label(gray < threshold_otsu(gray))
    if n == 0:  # blank image: score everything
        return np.ones(gray.shape, dtype=bool)
    largest = np.bincount(blobs.ravel())[1:].argmax() + 1
    fg = ndimage.binary_fill_holes(blobs == largest)
    return ndimage.binary_dilation(fg, iterations=5)


@spaces.GPU
@torch.inference_mode()
def score(x, category):
    bank = models_db[category]["bank"]
    patches = extract_patch_embeddings(x[None].to(device))
    d = torch.cdist(patches, bank).min(dim=1).values
    hm = F.interpolate(d.reshape(1, 1, 28, 28), size=(224, 224),
                       mode="bilinear", align_corners=False)
    hm = TF.gaussian_blur(hm, kernel_size=[25, 25], sigma=[4.0, 4.0])[0, 0]

    if category == "screw":  # ignore the background
        fg = torch.from_numpy(foreground_mask(x)).to(device)
        patch_fg = F.max_pool2d(fg[None, None].float(), 8).flatten() > 0
        d = d[patch_fg]
        hm = hm * fg

    return d.max().item(), hm.cpu().numpy()


def inspect(img, category):
    if img is None:
        return None, "> NO IMAGE LOADED. INSERT DISK..."
    x = image_transform(img.convert("RGB"))
    s, hm = score(x, category)
    th = models_db[category]["threshold"]

    heat = np.clip((hm - 0.6 * th) / (0.9 * th), 0, 1)
    alpha = 0.7 * heat[..., None]
    out = (1 - alpha) * unnormalize(x) + alpha * plt.cm.jet(heat)[..., :3]
    out = Image.fromarray((out * 255).astype(np.uint8)).resize((448, 448))

    verdict = "!! DEFECT DETECTED !!" if s >= th else "OK - PASSED"
    report = f"> SCORE     : {s:.2f}\n> THRESHOLD : {th:.2f}\n> VERDICT   : {verdict}"
    if category == "screw":
        report += "\n> NOTE      : SCREW MODE MISSES SOME DEFECTS"
    return out, report


CSS = """
:root, .dark {
  --body-background-fill:#008080; --background-fill-primary:#c0c0c0;
  --block-background-fill:#c0c0c0; --input-background-fill:#fff;
  --body-text-color:#000; --block-label-text-color:#fff;
  --block-title-text-color:#fff; --block-label-background-fill:#5b2a86;
  --block-title-background-fill:#5b2a86; --block-radius:0px; --radius-lg:0px;
}
* { font-family:'Courier New', monospace !important; border-radius:0 !important; }
.block { border:3px solid !important; border-color:#fff #404040 #404040 #fff !important; }
#title { background:linear-gradient(90deg,#000080,#8a2be2,#ff1493); padding:10px 16px; }
#title * { color:#fff !important; }
#stripes { height:14px; background:linear-gradient(#e63946 0 20%,#ff8c00 0 40%,
           #ffd60a 0 60%,#2dc653 0 80%,#1e90ff 0); }
#scan { background:#ff4fa3 !important; color:#000 !important; font-weight:bold;
        border:4px solid !important;
        border-color:#ffc2df #8b1e55 #8b1e55 #ffc2df !important; }
#scan:active { border-color:#8b1e55 #ffc2df #ffc2df #8b1e55 !important; }
#report textarea { background:#fff3a0 !important; color:#000080 !important;
                   font-weight:bold; }
"""

new_api = int(gr.__version__.split(".")[0]) >= 6  # CSS moved in Gradio 6

with gr.Blocks(**({} if new_api else {"css": CSS})) as demo:
    gr.Markdown("## 💾 DEFECT_SCAN.EXE   [_][□][X]", elem_id="title")
    gr.HTML("<div id='stripes'></div>")
    gr.Markdown(
        "**Spot defects in bottles and screws.** This model learned only from "
        "good products and highlights whatever looks unusual (PatchCore + "
        "Wide ResNet-50, PyTorch). Upload an MVTec AD style photo, pick the "
        "product and run the scan."
    )
    with gr.Row():
        with gr.Column():
            cat = gr.Radio(["bottle", "screw"], value="bottle", label="📁 Select product")
            inp = gr.Image(type="pil", label="🖼️ input.png")
            btn = gr.Button("▶ RUN SCAN", elem_id="scan")
        with gr.Column():
            out_img = gr.Image(label="🔥 heatmap.bmp")
            out_txt = gr.Textbox(label="📝 report.txt", lines=4, elem_id="report")
    gr.Markdown("Trained on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) "
                "(CC BY-NC-SA 4.0). Non-commercial demo.")
    btn.click(inspect, [inp, cat], [out_img, out_txt])

demo.launch(**({"css": CSS} if new_api else {}))
