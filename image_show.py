import sys, os
sys.path.append(os.path.dirname(__file__))
import cv2
import torch
from torchvision.transforms import Compose, ToTensor

# Add repo root to path (so depth_anything_v2 can be imported)


from depth_anything_v2.dpt import DepthAnythingV2

# ------------------ CONFIG ------------------
# Path to your checkpoints folder
ckpt_dir = os.path.join(os.path.dirname(__file__), "checkpoints")

# Path to input image
img_path = r"C:\Users\allwi\OneDrive\Pictures\Camera Roll\photo1.jpg"
# --------------------------------------------

# Detect checkpoint automatically
ckpt_map = {
    "depth_anything_v2_small.pth": "vits",
    "depth_anything_v2_base.pth": "vitb",
    "depth_anything_v2_large.pth": "vitl",
}

ckpt_file, encoder = None, None
for fname, enc in ckpt_map.items():
    fpath = os.path.join(ckpt_dir, fname)
    if os.path.exists(fpath):
        ckpt_file, encoder = fpath, enc
        break

if ckpt_file is None:
    raise FileNotFoundError(
        f"No checkpoint found in {ckpt_dir}. "
        "Please download one of: depth_anything_v2_small.pth / base / large."
    )

print(f"[INFO] Using checkpoint: {ckpt_file} with encoder: {encoder}")

# ----- Load model -----
model = DepthAnythingV2(encoder=encoder)
state_dict = torch.load(ckpt_file, map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# ----- Load image -----
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"Image not found at: {img_path}")

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Convert to tensor
transform = Compose([ToTensor()])
inp = transform(rgb).unsqueeze(0)

# Run inference
with torch.no_grad():
    depth = model(inp).squeeze().cpu().numpy()

# Normalize depth for display
depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

# ----- Show images -----
cv2.imshow("Original", img)
cv2.imshow("Depth Map", depth_norm)
cv2.waitKey(0)
cv2.destroyAllWindows()
