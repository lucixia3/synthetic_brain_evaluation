import os
import shutil
import numpy as np
import imageio.v2 as imageio

# =========================
# CONFIGURATION
# =========================
SOURCE_DIR = "/Users/janacasaupueyo/Desktop/dataset_complet/SPADE_dataset_only_infarct/masks_test_val_rgb"
TARGET_DIR = "/Users/janacasaupueyo/Desktop/dataset_complet/SPADE_dataset_only_infarct/masks_test_val_rgb_infarct"

INFARCT_RGB = (179, 38, 38)

# Crear carpeta destino si no existe
os.makedirs(TARGET_DIR, exist_ok=True)

# =========================
# PROCESS IMAGES
# =========================
for fname in os.listdir(SOURCE_DIR):
    if not fname.lower().endswith(".png"):
        continue

    img_path = os.path.join(SOURCE_DIR, fname)
    img = imageio.imread(img_path)

    # Máscara binaria de infarto
    infarct_mask = np.all(img == np.array(INFARCT_RGB, dtype=np.uint8), axis=-1)

    # Si existe al menos un píxel de infarto → copiar
    if np.any(infarct_mask):
        shutil.copy(img_path, os.path.join(TARGET_DIR, fname))
