"""
Evaluación unificada de máscaras: 3 modelos vs real (baseline).

Métricas calculadas:
  - FID  (Frechet Distance, RadDino features)        ↓ menor mejor
  - FRD  (Frechet Radiomics Distance, desde carpetas) ↓ menor mejor
  - KID  (Kernel Distance, RadDino features)          ↓ menor mejor
  - Precision  (PRScores, RadDino)                    ↑ mayor mejor
  - Recall     (PRScores, RadDino)                    ↑ mayor mejor
  - Vendi Score (diversidad sintética)                ↑ mayor mejor
  - LPIPS (pareado, por nombre)                       ↓ menor mejor
  - MS-SSIM (pareado)                                 ↑ mayor mejor
  - SSIM    (pareado)                                 ↑ mayor mejor
  - PSNR    (pareado)                                 ↑ mayor mejor

Nota: FRD se calcula directamente desde carpetas de imágenes usando radiomics
(FrechetRadiomicsDistanceFromFolders), independientemente de las features RadDino.

Uso:
    python evaluation_new.py \\
        --real_path   /data/masks/real \\
        --model1_path /data/masks/model1 \\
        --model2_path /data/masks/model2 \\
        --model3_path /data/masks/model3 \\
        --model_names "SegDiff,SPADE,MyModel" \\
        --output_dir  ./eval_results

    # Con solo 2 modelos:
    python evaluation_new.py \\
        --real_path   /data/masks/real \\
        --model1_path /data/masks/model1 \\
        --model2_path /data/masks/model2 \\
        --model_names "ModelA,ModelB" \\
        --output_dir  ./eval_results

Autor: (adaptado de evaluate_final_images.py / ROI_FRD.py)
Fecha: 2026
"""

import argparse
import os
import sys
import time
import json
import shutil
import tempfile
from collections import OrderedDict
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image

try:
    import synthval.features_extraction as features_extraction
    import synthval.metrics as metrics
except ImportError as e:
    print(f"Error: No se pudieron importar los módulos de synthval: {e}")
    print("Asegúrate de que 'synthval' está instalado y en el PYTHONPATH.")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────────────────────

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

# Criterio de cada métrica (para la tabla comparativa)
METRIC_CRITERIA: Dict[str, str] = {
    "FID":       "menor mejor",
    "FRD":       "menor mejor",
    "KID":       "menor mejor",
    "Precision": "mayor mejor",
    "Recall":    "mayor mejor",
    "Vendi":     "mayor mejor",
    "LPIPS":     "menor mejor",
    "MS-SSIM":   "mayor mejor",
    "SSIM":      "mayor mejor",
    "PSNR":      "mayor mejor",
}

LOWER_IS_BETTER = {"FID", "FRD", "KID", "LPIPS"}
HIGHER_IS_BETTER = {"Precision", "Recall", "Vendi", "MS-SSIM", "SSIM", "PSNR"}


# ─────────────────────────────────────────────────────────────────────────────
# UTILIDADES DE ARCHIVO
# ─────────────────────────────────────────────────────────────────────────────

def list_images(folder: str) -> List[str]:
    return sorted([
        os.path.join(folder, f) for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
        and not f.startswith(".")
    ])


def match_by_name(real_files: List[str],
                  model_files: List[str],
                  model_name: str) -> Tuple[List[str], List[str]]:
    """
    Empareja real y modelo por nombre de archivo (sin extensión).
    Si no hay coincidencias directas, intenta matching por sufijo
    (maneja prefijos como 'condon_101_057' → '101_057').
    """
    real_dict  = {os.path.splitext(os.path.basename(f))[0]: f for f in real_files}
    model_dict = {os.path.splitext(os.path.basename(f))[0]: f for f in model_files}

    # 1. Matching directo
    common = sorted(set(real_dict) & set(model_dict))
    if common:
        print(f"  [{model_name}] {len(common)} pares emparejados por nombre directo")
        return [real_dict[k] for k in common], [model_dict[k] for k in common]

    # 2. Matching por sufijo: real_stem es sufijo de model_stem
    # (ej: real='101_057', model='condon_101_057')
    suffix_map: Dict[str, str] = {}
    for mstem, mpath in model_dict.items():
        for rstem in real_dict:
            if mstem.endswith(rstem) or mstem.endswith("_" + rstem):
                suffix_map[rstem] = mstem
                break
    if suffix_map:
        matched_real_keys = sorted(suffix_map.keys())
        print(f"  [{model_name}] {len(matched_real_keys)} pares emparejados por sufijo "
              f"(prefijo detectado en modelo)")
        return ([real_dict[k] for k in matched_real_keys],
                [model_dict[suffix_map[k]] for k in matched_real_keys])

    # 3. Matching por prefijo: real_stem es prefijo de model_stem
    # (ej: real='101_057', model='101_057_ema')
    prefix_map: Dict[str, str] = {}
    for rstem in real_dict:
        for mstem in model_dict:
            if mstem.startswith(rstem + "_") or mstem.startswith(rstem):
                if rstem not in prefix_map:
                    prefix_map[rstem] = mstem
    if prefix_map:
        matched_real_keys = sorted(prefix_map.keys())
        print(f"  [{model_name}] {len(matched_real_keys)} pares emparejados por prefijo "
              f"(sufijo detectado en modelo, ej: _ema)")
        return ([real_dict[k] for k in matched_real_keys],
                [model_dict[prefix_map[k]] for k in matched_real_keys])

    # 4. Fallback: orden alfabético
    print(f"  AVISO [{model_name}]: sin nombres coincidentes. Usando orden alfabético.")
    n = min(len(real_files), len(model_files))
    return sorted(real_files)[:n], sorted(model_files)[:n]


def resize_to_match(real_paths: List[str],
                    synth_paths: List[str],
                    out_dir: str) -> List[str]:
    """Redimensiona reales al tamaño de cada sintética correspondiente."""
    os.makedirs(out_dir, exist_ok=True)
    resized = []
    for rp, sp in zip(real_paths, synth_paths):
        img_r = Image.open(rp).convert("L")
        img_s = Image.open(sp).convert("L")
        if img_r.size != img_s.size:
            img_r = img_r.resize(img_s.size, Image.LANCZOS)
        out = os.path.join(out_dir, os.path.basename(rp))
        img_r.save(out)
        resized.append(out)
    return resized


def copy_files(src_list: List[str], dst_dir: str, prefix: str = "") -> None:
    """Copia archivos al directorio destino, opcionalmente con prefijo en el nombre.
    El prefijo 'm_' en carpetas de modelo evita que FRD detecte pares identicos
    y falle con 'Dataset is paired' cuando real y modelo tienen el mismo nombre."""
    os.makedirs(dst_dir, exist_ok=True)
    for src in src_list:
        name = prefix + os.path.basename(src)
        shutil.copy(src, os.path.join(dst_dir, name))


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTOR DE CARACTERÍSTICAS
# ─────────────────────────────────────────────────────────────────────────────

def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def init_extractor() -> features_extraction.RadDinoFeatureExtractor:
    print("  Cargando RadDino (microsoft/rad-dino)...", end=" ", flush=True)
    ext = features_extraction.RadDinoFeatureExtractor()
    print("listo")
    return ext


def extract_features(extractor, folder: str, label: str,
                     batch_size: int, verbose: bool) -> pd.DataFrame:
    t0 = time.time()
    df = extractor.get_features_df(
        source_folder_path=folder,
        save_path=None,
        batch_size=batch_size,
        verbose=verbose
    )
    print(f"  [{label}] features: {df.shape}  ({time.time()-t0:.1f}s)")
    device = detect_device()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS INDIVIDUALES
# ─────────────────────────────────────────────────────────────────────────────

def compute_fid(real_feat: pd.DataFrame, model_feat: pd.DataFrame) -> Optional[float]:
    try:
        return float(metrics.FrechetDistance().calculate(real_feat, model_feat))
    except Exception as e:
        print(f"    FID error: {e}")
        return None


def compute_frd_from_folders(real_folder: str, model_folder: str) -> Optional[float]:
    """FRD calculado directamente desde carpetas con radiomics (independiente de RadDino)."""
    try:
        calc = metrics.FrechetRadiomicsDistanceFromFolders(
            parallelize=True,
            force_compute_fresh=False
        )
        return float(calc.calculate_from_folders(real_folder, model_folder))
    except Exception as e:
        print(f"    FRD error: {e}")
        return None


def compute_kid(real_feat: pd.DataFrame, model_feat: pd.DataFrame) -> Optional[float]:
    try:
        return float(metrics.KernelDistance(max_subset_size=500, num_subsets=50)
                     .calculate(real_feat, model_feat))
    except Exception as e:
        print(f"    KID error: {e}")
        return None


def compute_precision_recall(real_feat: pd.DataFrame,
                              model_feat: pd.DataFrame) -> Tuple[Optional[float], Optional[float]]:
    try:
        pr = metrics.PRScores(row_batch_size=25000, col_batch_size=50000, num_nearest_n=3)
        p, r = pr.calculate(real_feat, model_feat)
        return float(p), float(r)
    except Exception as e:
        print(f"    P&R error: {e}")
        return None, None


def compute_vendi(real_feat: pd.DataFrame, model_feat: pd.DataFrame) -> Optional[float]:
    try:
        return float(metrics.VendiScore(normalize=True).calculate(real_feat, model_feat))
    except Exception as e:
        print(f"    Vendi error: {e}")
        return None


def compute_lpips(real_paths: List[str], model_paths: List[str],
                  device: str) -> Optional[float]:
    MIN_SIZE = 32
    valid_r, valid_m = [], []
    for rp, mp in zip(real_paths, model_paths):
        w, h = Image.open(rp).size
        if w >= MIN_SIZE and h >= MIN_SIZE:
            valid_r.append(rp)
            valid_m.append(mp)
    if not valid_r:
        return None
    try:
        return float(metrics.LPIPSMetric(net="vgg", device=device)
                     .calculate_from_paths(valid_r, valid_m))
    except Exception as e:
        print(f"    LPIPS error: {e}")
        return None


def compute_msssim(real_paths: List[str], model_paths: List[str]) -> Optional[float]:
    try:
        return float(metrics.MSSSIMMetric(data_range=1.0)
                     .calculate_from_paths(real_paths, model_paths))
    except Exception as e:
        print(f"    MS-SSIM error: {e}")
        return None


def compute_ssim(real_paths: List[str], model_paths: List[str]) -> Optional[float]:
    try:
        return float(metrics.SSIMMetric(data_range=1.0)
                     .calculate_from_paths(real_paths, model_paths))
    except Exception as e:
        print(f"    SSIM error: {e}")
        return None


def compute_psnr(real_paths: List[str], model_paths: List[str]) -> Optional[float]:
    try:
        return float(metrics.PSNRMetric(max_val=1.0)
                     .calculate_from_paths(real_paths, model_paths))
    except Exception as e:
        print(f"    PSNR error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# EVALUACIÓN DE UN MODELO
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model_name: str,
                   real_feat: pd.DataFrame,
                   model_feat: pd.DataFrame,
                   real_paired_paths: List[str],
                   model_paired_paths: List[str],
                   real_folder_for_frd: str,
                   model_folder_for_frd: str,
                   device: str) -> Dict[str, Optional[float]]:
    """
    Calcula todas las métricas para un modelo contra real.

    - FRD: calculado desde carpetas de imágenes (radiomics, independiente de RadDino)
    - Resto de métricas basadas en features RadDino o píxeles pareados
    """
    print(f"\n  {'─'*60}")
    print(f"  Evaluando: {model_name}")
    print(f"  {'─'*60}")

    results: Dict[str, Optional[float]] = OrderedDict()

    # ── Métricas de distribución (RadDino features) ──────────────────────────

    print(f"  [1/10] FID...", end=" ", flush=True)
    t = time.time()
    results["FID"] = compute_fid(real_feat, model_feat)
    _print_result(results["FID"], time.time() - t)

    print(f"  [2/10] FRD (radiomics, desde carpetas)...", end=" ", flush=True)
    t = time.time()
    results["FRD"] = compute_frd_from_folders(real_folder_for_frd, model_folder_for_frd)
    _print_result(results["FRD"], time.time() - t)

    print(f"  [3/10] KID...", end=" ", flush=True)
    t = time.time()
    results["KID"] = compute_kid(real_feat, model_feat)
    _print_result(results["KID"], time.time() - t)

    print(f"  [4/10] Precision & Recall...", end=" ", flush=True)
    t = time.time()
    p, r = compute_precision_recall(real_feat, model_feat)
    results["Precision"] = p
    results["Recall"] = r
    elapsed = time.time() - t
    if p is not None:
        print(f"P={p:.6f}  R={r:.6f}  ({elapsed:.1f}s)")
    else:
        print(f"ERROR  ({elapsed:.1f}s)")

    print(f"  [5/10] Vendi Score...", end=" ", flush=True)
    t = time.time()
    results["Vendi"] = compute_vendi(real_feat, model_feat)
    _print_result(results["Vendi"], time.time() - t)

    # ── Métricas pareadas (pixel-level) ──────────────────────────────────────

    print(f"  [6/10] LPIPS...", end=" ", flush=True)
    t = time.time()
    results["LPIPS"] = compute_lpips(real_paired_paths, model_paired_paths, device)
    _print_result(results["LPIPS"], time.time() - t)

    print(f"  [7/10] MS-SSIM...", end=" ", flush=True)
    t = time.time()
    results["MS-SSIM"] = compute_msssim(real_paired_paths, model_paired_paths)
    _print_result(results["MS-SSIM"], time.time() - t)

    print(f"  [8/10] SSIM...", end=" ", flush=True)
    t = time.time()
    results["SSIM"] = compute_ssim(real_paired_paths, model_paired_paths)
    _print_result(results["SSIM"], time.time() - t)

    print(f"  [9/10] PSNR...", end=" ", flush=True)
    t = time.time()
    results["PSNR"] = compute_psnr(real_paired_paths, model_paired_paths)
    _print_result(results["PSNR"], time.time() - t)

    return results


def _print_result(val: Optional[float], elapsed: float) -> None:
    if val is not None:
        print(f"{val:.6f}  ({elapsed:.1f}s)")
    else:
        print(f"ERROR  ({elapsed:.1f}s)")


# ─────────────────────────────────────────────────────────────────────────────
# TABLA COMPARATIVA
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(model_names: List[str],
                            all_results: Dict[str, Dict[str, Optional[float]]],
                            n_images: int) -> None:
    metrics_order = list(METRIC_CRITERIA.keys())
    col_w = 14
    name_w = 12

    print("\n" + "=" * (name_w + col_w * len(model_names) + 20))
    print("  TABLA COMPARATIVA  (real como baseline)")
    print(f"  Imágenes por conjunto: {n_images}")
    print("=" * (name_w + col_w * len(model_names) + 20))

    # Cabecera
    header = f"  {'Métrica':<{name_w}}"
    for mn in model_names:
        header += f"  {mn[:col_w-2]:>{col_w-2}}"
    header += f"  {'Criterio':>10}"
    print(header)
    print("  " + "-" * (name_w + col_w * len(model_names) + 12))

    wins: Dict[str, int] = {mn: 0 for mn in model_names}

    for metric in metrics_order:
        row = f"  {metric:<{name_w}}"
        values = [(mn, all_results[mn].get(metric)) for mn in model_names]

        # Determinar el mejor
        valid = [(mn, v) for mn, v in values if v is not None]
        best_name = None
        if valid:
            if metric in LOWER_IS_BETTER:
                best_name = min(valid, key=lambda x: x[1])[0]
            elif metric in HIGHER_IS_BETTER:
                best_name = max(valid, key=lambda x: x[1])[0]

        for mn, val in values:
            if val is None:
                cell = "ERROR"
            else:
                cell = f"{val:.6f}"
            if mn == best_name:
                cell = cell + " *"
                wins[mn] += 1
            row += f"  {cell:>{col_w-2}}"

        row += f"  {METRIC_CRITERIA[metric]:>10}"
        print(row)

    print("  " + "-" * (name_w + col_w * len(model_names) + 12))

    # Resumen de victorias
    print("\n  VICTORIAS POR MODELO (* = mejor en esa métrica):")
    for mn in model_names:
        print(f"    {mn}: {wins[mn]} métricas")

    overall = max(wins, key=lambda k: wins[k])
    print(f"\n  MEJOR MODELO GLOBAL: {overall}  ({wins[overall]} victorias)")
    print("=" * (name_w + col_w * len(model_names) + 20))


# ─────────────────────────────────────────────────────────────────────────────
# GUARDADO DE RESULTADOS
# ─────────────────────────────────────────────────────────────────────────────

def save_results(model_names: List[str],
                 all_results: Dict[str, Dict[str, Optional[float]]],
                 metadata: Dict[str, Any],
                 output_dir: str,
                 timestamp: str) -> None:
    metrics_order = list(METRIC_CRITERIA.keys())

    # CSV: una fila por métrica, una columna por modelo
    rows = []
    for metric in metrics_order:
        row = {"Metric": metric, "Criterio": METRIC_CRITERIA[metric]}
        for mn in model_names:
            val = all_results[mn].get(metric)
            row[mn] = val if val is not None else "ERROR"
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, f"evaluation_masks_{timestamp}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  CSV guardado  -> {csv_path}")

    # JSON completo
    def _default(obj):
        if hasattr(obj, "item"):
            return obj.item()
        if isinstance(obj, tuple):
            return list(obj)
        return str(obj)

    json_data = {
        "metadata": metadata,
        "results": {mn: all_results[mn] for mn in model_names},
        "metric_criteria": METRIC_CRITERIA,
    }
    json_path = os.path.join(output_dir, f"evaluation_masks_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=_default)
    print(f"  JSON guardado -> {json_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluación unificada de máscaras: 3 modelos vs real (baseline)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplo:
  python evaluation_new.py \\
      --real_path   /data/masks/real \\
      --model1_path /data/masks/segdiff \\
      --model2_path /data/masks/spade \\
      --model3_path /data/masks/mymodel \\
      --model_names "SegDiff,SPADE,MyModel" \\
      --output_dir  ./eval_results

Nota: --model3_path es opcional (funciona con 1 o 2 modelos también).
        """
    )
    parser.add_argument("--real_path",   required=True,
                        help="Carpeta con máscaras REALES (ground truth / baseline)")
    parser.add_argument("--model1_path", required=True,
                        help="Carpeta con máscaras del Modelo 1")
    parser.add_argument("--model2_path", default=None,
                        help="Carpeta con máscaras del Modelo 2 (opcional)")
    parser.add_argument("--model3_path", default=None,
                        help="Carpeta con máscaras del Modelo 3 (opcional)")
    parser.add_argument("--model_names", default=None,
                        help="Nombres de los modelos separados por coma (ej: 'SegDiff,SPADE,MyModel'). "
                             "Por defecto: Model1,Model2,Model3")
    parser.add_argument("--batch_size",  type=int, default=8,
                        help="Batch size para RadDino (default: 8)")
    parser.add_argument("--output_dir",  default="./evaluation_results",
                        help="Directorio de salida (default: ./evaluation_results)")
    parser.add_argument("--quiet",       action="store_true",
                        help="Modo silencioso durante extracción de features")

    args = parser.parse_args()

    # ── Recopilar modelos ─────────────────────────────────────────────────────
    model_paths_raw = [args.model1_path]
    if args.model2_path:
        model_paths_raw.append(args.model2_path)
    if args.model3_path:
        model_paths_raw.append(args.model3_path)

    if args.model_names:
        default_names = [f"Model{i+1}" for i in range(len(model_paths_raw))]
        provided = [n.strip() for n in args.model_names.split(",")]
        model_names = (provided + default_names)[:len(model_paths_raw)]
    else:
        model_names = [f"Model{i+1}" for i in range(len(model_paths_raw))]

    # ── Validar rutas ─────────────────────────────────────────────────────────
    all_paths = [("real", args.real_path)] + list(zip(model_names, model_paths_raw))
    for label, path in all_paths:
        if not os.path.isdir(path):
            print(f"Error: '{label}' no existe o no es directorio: {path}")
            sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    device = detect_device()

    # ── Cabecera ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  EVALUACIÓN DE MÁSCARAS: 3 MODELOS vs REAL")
    print("=" * 70)
    print(f"  Dispositivo : {device}")
    print(f"  Batch size  : {args.batch_size}")
    print(f"  Real        : {args.real_path}")
    for mn, mp in zip(model_names, model_paths_raw):
        print(f"  {mn:<12}: {mp}")
    print(f"  Salida      : {args.output_dir}")
    print()

    # ── Leer listas de imágenes ───────────────────────────────────────────────
    print("[1/4] Leyendo imágenes...")
    real_files = list_images(args.real_path)
    if not real_files:
        print(f"Error: no hay imágenes en {args.real_path}")
        sys.exit(1)
    print(f"  Real: {len(real_files)} imágenes")

    model_files: Dict[str, List[str]] = {}
    for mn, mp in zip(model_names, model_paths_raw):
        files = list_images(mp)
        if not files:
            print(f"Error: no hay imágenes en {mp}  ({mn})")
            sys.exit(1)
        print(f"  {mn}: {len(files)} imágenes")
        model_files[mn] = files

    # ── Preparar directorios temporales ──────────────────────────────────────
    print("\n[2/4] Preparando imágenes (emparejamiento y resize)...")
    temp_dir = tempfile.mkdtemp(prefix="eval_masks_")

    try:
        # Para cada modelo: emparejar por nombre y redimensionar reales
        real_paired:   Dict[str, List[str]] = {}
        model_paired:  Dict[str, List[str]] = {}
        real_resized:  Dict[str, List[str]] = {}
        real_feat_dir: Dict[str, str] = {}
        model_feat_dir: Dict[str, str] = {}

        n_images = None  # número final de pares (usamos el mínimo de todos)

        for mn in model_names:
            rp, mp = match_by_name(real_files, model_files[mn], mn)

            # Redimensionar reales al tamaño del modelo (para métricas pixel-level)
            resized_dir = os.path.join(temp_dir, f"real_resized_{mn}")
            rp_resized = resize_to_match(rp, mp, resized_dir)

            # Directorios para extracción de features
            real_feat_d  = os.path.join(temp_dir, f"real_feat_{mn}")
            model_feat_d = os.path.join(temp_dir, f"model_feat_{mn}")
            copy_files(rp_resized, real_feat_d)
            copy_files(mp, model_feat_d, prefix="m_")

            real_paired[mn]   = rp_resized
            model_paired[mn]  = mp
            real_resized[mn]  = rp_resized
            real_feat_dir[mn]  = real_feat_d
            model_feat_dir[mn] = model_feat_d

            n = len(rp)
            if n_images is None or n < n_images:
                n_images = n

        print(f"\n  Pares finales por modelo: {n_images}")

        # ── Extraer features RadDino ──────────────────────────────────────────
        print("\n[3/4] Extrayendo features RadDino...")
        extractor = init_extractor()

        real_features:  Dict[str, pd.DataFrame] = {}
        model_features: Dict[str, pd.DataFrame] = {}

        for mn in model_names:
            real_features[mn]  = extract_features(
                extractor, real_feat_dir[mn],  f"real -> {mn}",
                args.batch_size, not args.quiet
            )
            model_features[mn] = extract_features(
                extractor, model_feat_dir[mn], mn,
                args.batch_size, not args.quiet
            )

        # ── Calcular métricas ─────────────────────────────────────────────────
        print("\n[4/4] Calculando métricas...")
        all_results: Dict[str, Dict[str, Optional[float]]] = {}

        for mn in model_names:
            all_results[mn] = evaluate_model(
                model_name=mn,
                real_feat=real_features[mn],
                model_feat=model_features[mn],
                real_paired_paths=real_paired[mn],
                model_paired_paths=model_paired[mn],
                real_folder_for_frd=real_feat_dir[mn],
                model_folder_for_frd=model_feat_dir[mn],
                device=device,
            )

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    # ── Tabla comparativa ─────────────────────────────────────────────────────
    print_comparison_table(model_names, all_results, n_images)

    # ── Guardar resultados ────────────────────────────────────────────────────
    print("\nGuardando resultados...")
    metadata = {
        "timestamp":   timestamp,
        "real_path":   args.real_path,
        "models":      {mn: mp for mn, mp in zip(model_names, model_paths_raw)},
        "n_pairs":     n_images,
        "extractor":   "RadDino (microsoft/rad-dino)",
        "batch_size":  args.batch_size,
        "device":      device,
        "note_frd":    "FRD calculado via FrechetRadiomicsDistanceFromFolders (radiomics, independiente de RadDino)",
    }
    save_results(model_names, all_results, metadata, args.output_dir, timestamp)

    print("\n" + "=" * 70)
    print("  EVALUACION COMPLETADA")
    print("=" * 70)
    print(f"  Resultados en: {args.output_dir}\n")


if __name__ == "__main__":
    main()
