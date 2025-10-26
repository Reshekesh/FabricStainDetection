from PIL import Image
import numpy as np

# ----------- CONFIGURATION ------------
input_image_path = "fabric.jpg"  # place your image in main folder
output_mask_path = "mask.png"    # output mask

# HSV range for stains (example for brown/yellow stains)
# H: 0-179, S: 0-255, V: 0-255
lower_hsv = np.array([10, 50, 50])
upper_hsv = np.array([30, 255, 255])
# -------------------------------------

# Convert PIL image to numpy array
image = Image.open(input_image_path).convert("RGB")
image_np = np.array(image)

# Convert RGB to HSV manually
def rgb_to_hsv(image_np):
    image_np = image_np / 255.0
    r, g, b = image_np[:,:,0], image_np[:,:,1], image_np[:,:,2]
    cmax = np.max(image_np, axis=2)
    cmin = np.min(image_np, axis=2)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    s = np.zeros_like(cmax)
    v = cmax

    # Hue calculation
    mask = delta != 0
    r_mask = (cmax == r) & mask
    g_mask = (cmax == g) & mask
    b_mask = (cmax == b) & mask

    h[r_mask] = (60 * ((g[r_mask] - b[r_mask]) / delta[r_mask])) % 360
    h[g_mask] = (60 * ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 120) % 360
    h[b_mask] = (60 * ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 240) % 360

    s[cmax != 0] = delta[cmax != 0] / cmax[cmax != 0]

    # Scale H, S, V to OpenCV HSV format
    h = (h / 2).astype(np.uint8)    # 0-179
    s = (s * 255).astype(np.uint8)  # 0-255
    v = (v * 255).astype(np.uint8)  # 0-255

    hsv_image = np.stack([h, s, v], axis=2)
    return hsv_image

hsv_image = rgb_to_hsv(image_np)

# Create mask
mask = np.zeros((hsv_image.shape[0], hsv_image.shape[1]), dtype=np.uint8)
mask[((hsv_image >= lower_hsv) & (hsv_image <= upper_hsv)).all(axis=2)] = 255

# Save mask
mask_image = Image.fromarray(mask)
mask_image.save(output_mask_path)

print(f"Mask saved at {output_mask_path}")
