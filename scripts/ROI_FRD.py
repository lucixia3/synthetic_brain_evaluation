"""
Script para comparar la calidad de imágenes CT sintéticas calculando el FRD
en múltiples Regiones de Interés (ROIs) definidas por colores en máscaras RGB.

Mapa de colores de las máscaras:
    (0,   0,   0)   → Background
    (140, 128, 115) → Soft tissue
    (255, 255, 255) → Bone
    (64,  115, 140) → CSF
    (217, 217, 217) → White matter
    (153, 153, 153) → Gray matter
    (179, 38,  38)  → Ischemic infarct

ROIs evaluadas en este script:
    infarct  → (179, 38, 38)                          [un solo color]
    csf      → (64, 115, 140)                         [un solo color]
    bone     → (255, 255, 255)                        [un solo color]
    gm_wm    → (217, 217, 217) + (153, 153, 153)      [unión GM + WM]

Para cada ROI calcula:
    • FRD SegDiff vs Real
    • FRD SPADE   vs Real
    (FRD = Frechet Radiomics Distance — menor es mejor)

Salida:
    • CSV  con tabla ROI × Método
    • JSON con todos los detalles y metadatos

Uso básico:
    python compare_frd_multi_roi.py \
        --real_path    /data/real \
        --segdiff_path /data/segdiff \
        --spade_path   /data/spade \
        --mask_path    /data/masks \
        --output_dir   ./frd_results

Autor: Jana Casaú Pueyo
Fecha: 2025
"""

import argparse
import os
import sys
import time
import json
import shutil
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image

try:
    import synthval.metrics as metrics
except ImportError as e:
    print(f"❌  No se pudo importar synthval: {e}")
    print("    Asegúrate de que 'synthval' está instalado y en el PYTHONPATH.")
    sys.exit(1)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  DEFINICIÓN DE ROIs                                                      ║
# ║                                                                          ║
# ║  Cada ROI puede tener uno o varios colores (lista de tuplas RGB).        ║
# ║  La máscara resultante es la UNIÓN de todos los colores listados.        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# Tipo: un color único O lista de colores (para ROIs compuestas)
ColorSpec = Union[Tuple[int, int, int], List[Tuple[int, int, int]]]

DEFAULT_ROIS: Dict[str, ColorSpec] = {
    "infarct": (179, 38,  38),                              # un color
    "csf":     (64,  115, 140),                             # un color
    "bone":    (255, 255, 255),                             # un color
    "gm_wm":   [(217, 217, 217), (153, 153, 153)],          # UNIÓN de dos colores
}

COLOR_TOLERANCE = 5   # tolerancia por canal RGB


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MÁSCARA BINARIA                                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def build_binary_mask(mask_path: str,
                      color_spec: ColorSpec,
                      tolerance: int) -> np.ndarray:
    """
    Crea una máscara booleana (H×W) con True donde el píxel coincide con
    cualquiera de los colores definidos en color_spec.
    """
    mask_rgb = np.array(Image.open(mask_path).convert("RGB"))

    # Normalizar a lista de colores
    colors = color_spec if isinstance(color_spec, list) else [color_spec]

    combined = np.zeros(mask_rgb.shape[:2], dtype=bool)
    for color in colors:
        diff = np.abs(mask_rgb - np.array(color))
        combined |= np.all(diff <= tolerance, axis=2)

    return combined


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  EXTRACCIÓN DE REGIÓN Y GUARDADO                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def extract_and_save_region(image_paths: List[str],
                             mask_paths: List[str],
                             out_dir: str,
                             color_spec: ColorSpec,
                             tolerance: int,
                             label: str) -> Tuple[int, int, float]:
    """
    Extrae la ROI de cada par (imagen, máscara) y guarda el recorte en out_dir.

    Returns
    -------
    n_saved  : imágenes guardadas con éxito
    skipped  : imágenes sin píxeles de esa ROI
    pct      : % medio de píxeles de región sobre la imagen completa
    """
    os.makedirs(out_dir, exist_ok=True)
    n_saved, skipped, pct_list = 0, 0, []

    for img_path, mask_path in zip(image_paths, mask_paths):
        # Cargar imagen en escala de grises
        image = np.array(Image.open(img_path).convert("L"))

        # Construir máscara (puede combinar varios colores)
        mask = build_binary_mask(mask_path, color_spec, tolerance)

        # Ajustar tamaño si difieren imagen y máscara
        if image.shape != mask.shape:
            image = np.array(
                Image.fromarray(image).resize(
                    (mask.shape[1], mask.shape[0]), Image.LANCZOS))

        n_roi = int(mask.sum())
        if n_roi == 0:
            skipped += 1
            continue

        pct_list.append(n_roi / mask.size * 100)

        # Recortar al bounding box de la ROI para no desperdiciar espacio
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        y0, y1 = np.where(rows)[0][[0, -1]]
        x0, x1 = np.where(cols)[0][[0, -1]]
        y1, x1 = y1 + 1, x1 + 1

        roi_img  = image[y0:y1, x0:x1]
        roi_mask = mask [y0:y1, x0:x1]
        roi_out  = np.where(roi_mask, roi_img, 0).astype(np.uint8)

        out_path = os.path.join(out_dir, os.path.basename(img_path))
        Image.fromarray(roi_out).save(out_path)
        n_saved += 1

    pct = float(np.mean(pct_list)) if pct_list else 0.0
    print(f"      [{label}] guardadas={n_saved}  "
          f"saltadas(sin ROI)={skipped}  región≈{pct:.2f}% px")
    return n_saved, skipped, pct


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CÁLCULO DE FRD                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def compute_frd(real_folder: str,
                synth_folder: str,
                label: str) -> Optional[float]:
    """
    Calcula FRD entre dos carpetas de imágenes.
    Usa el mismo número de muestras de cada lado.
    Devuelve el valor float o None si falla.
    """
    IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

    real_imgs  = sorted([os.path.join(real_folder,  f)
                         for f in os.listdir(real_folder)
                         if f.lower().endswith(IMG_EXTS)])
    synth_imgs = sorted([os.path.join(synth_folder, f)
                         for f in os.listdir(synth_folder)
                         if f.lower().endswith(IMG_EXTS)])

    if not real_imgs or not synth_imgs:
        print(f"      ⚠️  [{label}] Sin imágenes en alguna carpeta — FRD omitido")
        return None

    if len(real_imgs) != len(synth_imgs):
        n = min(len(real_imgs), len(synth_imgs))
        print(f"      ⚠️  [{label}] real={len(real_imgs)} synth={len(synth_imgs)} "
              f"→ equilibrando a {n}")

    t0 = time.time()
    try:
        calc = metrics.FrechetRadiomicsDistanceFromFolders(
            parallelize=True,
            force_compute_fresh=False
        )
        value = calc.calculate_from_folders(real_folder, synth_folder)
        elapsed = time.time() - t0
        print(f"      [{label}] FRD = {float(value):.6f}  ({elapsed:.1f}s)")
        return float(value)
    except Exception as e:
        print(f"      ✗ [{label}] Error calculando FRD: {e}")
        return None


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  EMPAREJADO DE ARCHIVOS                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def filter_images(folder: str) -> List[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
    return sorted([
        os.path.join(folder, f) for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in exts
    ])


def match_triplets(real_files: List[str],
                   synth_files: List[str],
                   mask_files:  List[str],
                   label: str) -> Tuple[List[str], List[str], List[str]]:
    """Empareja por nombre de archivo sin extensión."""
    real_d  = {os.path.splitext(os.path.basename(f))[0]: f for f in real_files}
    synth_d = {os.path.splitext(os.path.basename(f))[0]: f for f in synth_files}
    mask_d  = {os.path.splitext(os.path.basename(f))[0]: f for f in mask_files}

    common = sorted(set(real_d) & set(synth_d) & set(mask_d))
    if not common:
        raise ValueError(
            f"Sin nombres coincidentes entre real, {label} y máscaras.\n"
            f"  Muestras real:  {list(real_d.keys())[:5]}\n"
            f"  Muestras synth: {list(synth_d.keys())[:5]}\n"
            f"  Muestras mask:  {list(mask_d.keys())[:5]}"
        )
    print(f"  ✓ [{label}] {len(common)} triplets válidos (real + {label} + máscara)")
    return ([real_d[n] for n in common],
            [synth_d[n] for n in common],
            [mask_d[n]  for n in common])


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  IMPRESIÓN DE TABLA                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def print_results_table(rows: List[Dict]):
    print("\n" + "="*72)
    print("  TABLA DE RESULTADOS FRD POR ROI  (↓ menor es mejor)")
    print("="*72)
    print(f"  {'ROI':<12}  {'FRD SegDiff':>16}  {'FRD SPADE':>16}  {'Ganador':>10}")
    print("-"*72)

    for r in rows:
        seg = f"{r['frd_segdiff']:.6f}" if r['frd_segdiff'] is not None else "  ERROR  "
        spa = f"{r['frd_spade']  :.6f}" if r['frd_spade']   is not None else "  ERROR  "
        winner = r['winner']
        if winner == "SegDiff": seg += " ★"
        elif winner == "SPADE":  spa += " ★"
        print(f"  {r['roi']:<12}  {seg:>18}  {spa:>16}  {winner:>10}")

    print("="*72)
    seg_wins = sum(1 for r in rows if r['winner'] == "SegDiff")
    spa_wins = sum(1 for r in rows if r['winner'] == "SPADE")
    ties     = sum(1 for r in rows if r['winner'] == "Tie")
    print(f"\n  SegDiff ★: {seg_wins}  |  SPADE ★: {spa_wins}  |  Empates: {ties}")
    if seg_wins > spa_wins:
        print("  🏆 GANADOR GLOBAL: SegDiff")
    elif spa_wins > seg_wins:
        print("  🏆 GANADOR GLOBAL: SPADE")
    else:
        print("  🤝 EMPATE GLOBAL")
    print()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(
        description="FRD multi-ROI: SegDiff vs SPADE",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
ROIs y colores configurados:
  infarct  → RGB(179, 38,  38)
  csf      → RGB(64,  115, 140)
  bone     → RGB(255, 255, 255)
  gm_wm    → RGB(217, 217, 217) ∪ RGB(153, 153, 153)  [unión GM + WM]
"""
    )
    parser.add_argument("--real_path",       required=True, help="Carpeta con imágenes CT reales")
    parser.add_argument("--segdiff_path",    required=True, help="Carpeta con imágenes SegDiff")
    parser.add_argument("--spade_path",      required=True, help="Carpeta con imágenes SPADE")
    parser.add_argument("--mask_path",       required=True, help="Carpeta con máscaras RGB")
    parser.add_argument("--color_tolerance", type=int, default=COLOR_TOLERANCE,
                        help=f"Tolerancia en canales RGB (default: {COLOR_TOLERANCE})")
    parser.add_argument("--output_dir",      type=str, default="./frd_multi_roi_results",
                        help="Carpeta de salida (default: ./frd_multi_roi_results)")

    args = parser.parse_args()

    # Validar rutas
    for label, path in [("real",    args.real_path),
                         ("segdiff", args.segdiff_path),
                         ("spade",   args.spade_path),
                         ("masks",   args.mask_path)]:
        if not os.path.isdir(path):
            print(f"❌  La ruta '{label}' no existe o no es directorio: {path}")
            sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Cabecera ──────────────────────────────────────────────────────────
    print("\n" + "="*72)
    print("  FRD MULTI-ROI: SegDiff vs SPADE")
    print("="*72)
    print(f"  Métrica        : FRD (Frechet Radiomics Distance, ↓ menor = mejor)")
    print(f"  Tolerancia RGB : ±{args.color_tolerance}")
    print(f"  ROIs:")
    for name, cspec in DEFAULT_ROIS.items():
        if isinstance(cspec, list):
            colors_str = " ∪ ".join(f"RGB{c}" for c in cspec)
        else:
            colors_str = f"RGB{cspec}"
        print(f"    {name:<12} → {colors_str}")
    print(f"  Salida         : {args.output_dir}")
    print()

    # ── Emparejado de archivos ────────────────────────────────────────────
    print("[1/3] Emparejando imágenes con máscaras...")
    real_files    = filter_images(args.real_path)
    segdiff_files = filter_images(args.segdiff_path)
    spade_files   = filter_images(args.spade_path)
    mask_files    = filter_images(args.mask_path)

    print(f"  Encontrados — real:{len(real_files)}  segdiff:{len(segdiff_files)}"
          f"  spade:{len(spade_files)}  masks:{len(mask_files)}")

    try:
        real_seg, seg_matched, masks_seg = match_triplets(
            real_files, segdiff_files, mask_files, "SegDiff")
        real_spa, spa_matched, masks_spa = match_triplets(
            real_files, spade_files,   mask_files, "SPADE")
    except ValueError as e:
        print(f"\n❌  {e}")
        sys.exit(1)

    # Equilibrar número de triplets
    n = min(len(real_seg), len(real_spa))
    real_seg, seg_matched, masks_seg = real_seg[:n], seg_matched[:n], masks_seg[:n]
    real_spa, spa_matched, masks_spa = real_spa[:n], spa_matched[:n], masks_spa[:n]
    print(f"  ✓ Usando {n} triplets para comparación justa\n")

    # ── Bucle por ROI ─────────────────────────────────────────────────────
    print("[2/3] Extrayendo ROIs y calculando FRD...")
    print("-"*72)

    temp_dir = tempfile.mkdtemp(prefix="frd_multi_roi_")
    results_rows: List[Dict] = []

    try:
        for roi_name, color_spec in DEFAULT_ROIS.items():
            # Descripción legible del color (o colores) de esta ROI
            if isinstance(color_spec, list):
                color_desc = " + ".join(str(c) for c in color_spec)
            else:
                color_desc = str(color_spec)

            print(f"\n  ── ROI: {roi_name.upper()}  ({color_desc}) ──")

            # Directorios temporales para esta ROI
            d_real_seg = os.path.join(temp_dir, roi_name, "real_seg")
            d_seg      = os.path.join(temp_dir, roi_name, "seg")
            d_real_spa = os.path.join(temp_dir, roi_name, "real_spa")
            d_spa      = os.path.join(temp_dir, roi_name, "spa")

            # Extraer región para cada conjunto
            n_rs, skip_rs, pct_rs = extract_and_save_region(
                real_seg, masks_seg, d_real_seg,
                color_spec, args.color_tolerance, f"{roi_name}/real→seg")

            n_s, skip_s, pct_s = extract_and_save_region(
                seg_matched, masks_seg, d_seg,
                color_spec, args.color_tolerance, f"{roi_name}/segdiff")

            n_rp, skip_rp, pct_rp = extract_and_save_region(
                real_spa, masks_spa, d_real_spa,
                color_spec, args.color_tolerance, f"{roi_name}/real→spa")

            n_p, skip_p, pct_p = extract_and_save_region(
                spa_matched, masks_spa, d_spa,
                color_spec, args.color_tolerance, f"{roi_name}/spade")

            # Calcular FRD (mínimo 2 imágenes por lado)
            MIN_IMGS = 2
            if n_rs < MIN_IMGS or n_s < MIN_IMGS:
                print(f"      ⚠️  Imágenes insuficientes para FRD SegDiff "
                      f"(real={n_rs}, synth={n_s}) — omitido")
                frd_seg = None
            else:
                frd_seg = compute_frd(d_real_seg, d_seg, f"{roi_name} | SegDiff")

            if n_rp < MIN_IMGS or n_p < MIN_IMGS:
                print(f"      ⚠️  Imágenes insuficientes para FRD SPADE "
                      f"(real={n_rp}, synth={n_p}) — omitido")
                frd_spa = None
            else:
                frd_spa = compute_frd(d_real_spa, d_spa, f"{roi_name} | SPADE")

            # Determinar ganador (FRD: menor es mejor)
            if frd_seg is not None and frd_spa is not None:
                if   frd_seg < frd_spa: winner = "SegDiff"
                elif frd_spa < frd_seg: winner = "SPADE"
                else:                   winner = "Tie"
            else:
                winner = "N/A"

            results_rows.append({
                "roi":              roi_name,
                "color_spec":       color_desc,
                "frd_segdiff":      frd_seg,
                "frd_spade":        frd_spa,
                "winner":           winner,
                "n_valid_seg":      n_s,
                "n_valid_spa":      n_p,
                "skipped_seg":      skip_s,
                "skipped_spa":      skip_p,
                "region_pct_seg":   round(pct_s,  3),
                "region_pct_spa":   round(pct_p,  3),
            })

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    # ── Tabla de resultados ───────────────────────────────────────────────
    print_results_table(results_rows)

    # ── Guardar resultados ────────────────────────────────────────────────
    print("[3/3] Guardando resultados...")

    # CSV
    csv_cols = ["roi", "color_spec", "frd_segdiff", "frd_spade", "winner",
                "n_valid_seg", "n_valid_spa", "skipped_seg", "skipped_spa",
                "region_pct_seg", "region_pct_spa"]
    df = pd.DataFrame(results_rows)[csv_cols]
    csv_path = os.path.join(args.output_dir, f"frd_multi_roi_{timestamp}.csv")
    df.to_csv(csv_path, index=False)
    print(f"  ✓ CSV  → {csv_path}")

    # JSON
    def json_default(obj):
        if hasattr(obj, "item"):  return obj.item()
        if isinstance(obj, tuple): return list(obj)
        return str(obj)

    output_json = {
        "metadata": {
            "timestamp":        timestamp,
            "real_path":        args.real_path,
            "segdiff_path":     args.segdiff_path,
            "spade_path":       args.spade_path,
            "mask_path":        args.mask_path,
            "color_tolerance":  args.color_tolerance,
            "n_triplets":       n,
            "metric":           "FRD (Frechet Radiomics Distance)",
            "criterion":        "lower is better",
        },
        "roi_definitions": {
            name: (cspec if isinstance(cspec, list) else [list(cspec)])
            for name, cspec in DEFAULT_ROIS.items()
        },
        "results":  {r["roi"]: r for r in results_rows},
        "summary": {
            "segdiff_wins": sum(1 for r in results_rows if r["winner"] == "SegDiff"),
            "spade_wins":   sum(1 for r in results_rows if r["winner"] == "SPADE"),
            "ties":         sum(1 for r in results_rows if r["winner"] == "Tie"),
        }
    }
    json_path = os.path.join(args.output_dir, f"frd_multi_roi_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(output_json, f, indent=2, default=json_default)
    print(f"  ✓ JSON → {json_path}")

    print("\n✅  Proceso completado.\n")


if __name__ == "__main__":
    main()