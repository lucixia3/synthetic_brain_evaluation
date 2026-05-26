"""
Script de diagnóstico para comparar estadísticas de píxeles entre
imágenes reales, SegDiff y SPADE.

Uso:
    python diagnose_images.py \
        --real_path    /data/real \
        --segdiff_path /data/segdiff \
        --spade_path   /data/spade \
        --n_samples    20
"""

import argparse
import os
import sys
import numpy as np
from PIL import Image


def analyze_folder(folder: str, label: str, n_samples: int = 20) -> dict | None:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    files = sorted([
        os.path.join(folder, f) for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in exts
    ])

    if not files:
        print(f"  ❌ No se encontraron imágenes en: {folder}")
        return None

    files = files[:n_samples]

    print(f"\n{'='*60}")
    print(f"  {label}  ({len(files)} muestras)")
    print(f"  {folder}")
    print(f"{'='*60}")

    all_mins, all_maxs, all_means, all_medians, all_stds = [], [], [], [], []
    modes, dtypes, sizes = [], [], []

    for f in files:
        img = Image.open(f)
        modes.append(img.mode)
        sizes.append(img.size)
        arr = np.array(img)
        dtypes.append(str(arr.dtype))
        all_mins.append(float(arr.min()))
        all_maxs.append(float(arr.max()))
        all_means.append(float(arr.mean()))
        all_medians.append(float(np.median(arr)))
        all_stds.append(float(arr.std()))

    unique_modes  = set(modes)
    unique_dtypes = set(dtypes)
    unique_sizes  = set(sizes)

    global_min   = min(all_mins)
    global_max   = max(all_maxs)
    mean_median  = float(np.mean(all_medians))
    mean_mean    = float(np.mean(all_means))
    mean_std     = float(np.mean(all_stds))

    print(f"  Modo PIL   : {unique_modes}")
    print(f"  dtype      : {unique_dtypes}")
    print(f"  Tamaños    : {unique_sizes if len(unique_sizes) <= 5 else f'{len(unique_sizes)} tamaños distintos'}")
    print(f"\n  Estadísticas de intensidad:")
    print(f"    Global min     : {global_min:.2f}")
    print(f"    Global max     : {global_max:.2f}")
    print(f"    Mean of means  : {mean_mean:.2f}")
    print(f"    Mean of medians: {mean_median:.2f}")
    print(f"    Mean of stds   : {mean_std:.2f}")

    print(f"\n  Diagnóstico:")
    if global_max <= 1.0:
        print(f"  ⚠️  RANGO [0,1] — imágenes en float, no uint8 → multiplica por 255")
    elif global_min < 0:
        print(f"  ⚠️  VALORES NEGATIVOS (min={global_min:.2f}) — posible rango [-1,1]")
    else:
        print(f"  ✓  Rango correcto: [{global_min:.0f}, {global_max:.0f}]")

    if mean_median < 30:
        print(f"  ⚠️  Mediana muy baja ({mean_median:.1f}) — imágenes muy oscuras")
    elif mean_median > 220:
        print(f"  ⚠️  Mediana muy alta ({mean_median:.1f}) — imágenes muy brillantes")
    else:
        print(f"  ✓  Mediana razonable: {mean_median:.1f}")

    if mean_std > 70:
        print(f"  ⚠️  Std alta ({mean_std:.1f}) — alto contraste interno (bimodal?)")
    elif mean_std < 20:
        print(f"  ⚠️  Std baja ({mean_std:.1f}) — imágenes muy uniformes / poco contraste")
    else:
        print(f"  ✓  Std razonable: {mean_std:.1f}")

    return {
        "label":       label,
        "global_min":  global_min,
        "global_max":  global_max,
        "mean_median": mean_median,
        "mean_mean":   mean_mean,
        "mean_std":    mean_std,
        "modes":       list(unique_modes),
        "dtypes":      list(unique_dtypes),
        "sizes":       [list(s) for s in unique_sizes],
    }


def compare_all(stats: list[dict]):
    """Imprime tabla comparativa entre todas las carpetas."""
    valid = [s for s in stats if s is not None]
    if len(valid) < 2:
        return

    print(f"\n{'='*60}")
    print(f"  COMPARACIÓN ENTRE CARPETAS")
    print(f"{'='*60}")
    print(f"  {'':20} {'min':>8} {'max':>8} {'mean':>8} {'median':>8} {'std':>8}")
    print(f"  {'-'*60}")
    for s in valid:
        print(f"  {s['label']:<20} {s['global_min']:>8.1f} {s['global_max']:>8.1f} "
              f"{s['mean_mean']:>8.1f} {s['mean_median']:>8.1f} {s['mean_std']:>8.1f}")

    # Tomar real como referencia
    real = valid[0]
    print(f"\n  Diferencias respecto a REAL:")
    print(f"  {'':20} {'Δmedian':>10} {'Δmean':>10} {'Δstd':>10}")
    print(f"  {'-'*45}")
    for s in valid[1:]:
        d_median = s['mean_median'] - real['mean_median']
        d_mean   = s['mean_mean']   - real['mean_mean']
        d_std    = s['mean_std']    - real['mean_std']
        flag_median = " ⚠️" if abs(d_median) > 20 else ""
        flag_std    = " ⚠️" if abs(d_std)    > 20 else ""
        print(f"  {s['label']:<20} {d_median:>+10.1f}{flag_median}  "
              f"{d_mean:>+10.1f}  {d_std:>+10.1f}{flag_std}")

    print()

    # Diagnóstico final
    synths = valid[1:]
    stds   = [s['mean_std'] for s in synths]
    labels = [s['label']    for s in synths]

    if len(stds) == 2:
        diff_std = abs(stds[0] - stds[1])
        if diff_std > 15:
            higher = labels[stds.index(max(stds))]
            print(f"  🔍 Diferencia de std entre métodos: {diff_std:.1f}")
            print(f"     {higher} tiene contraste interno significativamente mayor.")
            print(f"     Esto explica FRD alto en ese método — las features de wavelet")
            print(f"     (HH/LH/HL) son muy sensibles a la distribución del contraste.")

    for s in synths:
        d_std = abs(s['mean_std'] - real['mean_std'])
        if d_std > 20:
            print(f"\n  🔴 {s['label']}: std muy diferente a real (Δ={d_std:.1f})")
            print(f"     Las features radiómicas de textura y wavelet serán muy distintas.")
            print(f"     → Revisa si el modelo genera artefactos o zonas de alto contraste.")


def main():
    parser = argparse.ArgumentParser(
        description="Diagnóstico de estadísticas de píxeles: real vs SegDiff vs SPADE"
    )
    parser.add_argument("--real_path",    required=True,  help="Carpeta de imágenes reales")
    parser.add_argument("--segdiff_path", required=True,  help="Carpeta de imágenes SegDiff")
    parser.add_argument("--spade_path",   required=True,  help="Carpeta de imágenes SPADE")
    parser.add_argument("--n_samples",    type=int, default=20,
                        help="Imágenes a muestrear por carpeta (default: 20)")
    args = parser.parse_args()

    for label, path in [("real", args.real_path),
                         ("segdiff", args.segdiff_path),
                         ("spade", args.spade_path)]:
        if not os.path.isdir(path):
            print(f"❌ No existe la carpeta {label}: {path}")
            sys.exit(1)

    stats_real    = analyze_folder(args.real_path,    "REAL",    args.n_samples)
    stats_segdiff = analyze_folder(args.segdiff_path, "SegDiff", args.n_samples)
    stats_spade   = analyze_folder(args.spade_path,   "SPADE",   args.n_samples)

    compare_all([stats_real, stats_segdiff, stats_spade])


if __name__ == "__main__":
    main()
