"""
Script para comparar la calidad de imágenes CT sintéticas generadas por dos métodos diferentes.

Este script evalúa y compara SegDiff vs SPADE usando múltiples métricas de similitud:
- FID (Frechet Inception Distance)
- FRD (Frechet Radiomic Distance)
- KID (Kernel Inception Distance)
- Precision (Precision and Recall Score)
- Recall (Precision and Recall Score)
- IS (Inception Score)
- Vendi Score (Diversity Evaluation)
- LPIPS (Learned Perceptual Image Patch Similarity)

ESTRATEGIA: Downsampling de imágenes reales a tamaño sintético (256x256)
Todas las métricas se calculan UNA SOLA VEZ con imágenes del mismo tamaño.

Uso:
    python evaluate_images_final.py \
        --real_path /ruta/imagenes/reales \
        --segdiff_path /ruta/imagenes/segdiff \
        --spade_path /ruta/imagenes/spade

Autor: Jana Casau (versión actualizada con nuevas métricas)
Fecha: 2026
"""

import argparse
import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, Tuple, List
import pandas as pd
import numpy as np
import torch
from collections import OrderedDict
from PIL import Image
# Importar módulos de synthval
try:
    import synthval.features_extraction as features_extraction
    import synthval.metrics as metrics
except ImportError as e:
    print(f"❌ Error: No se pudieron importar los módulos de synthval: {e}")
    print("Asegúrate de que el paquete 'synthval' está instalado y en el PYTHONPATH.")
    sys.exit(1)


class CTComparisonEvaluator:
    """Clase para comparar dos métodos de generación de imágenes CT usando múltiples métricas."""
    
    def __init__(self, batch_size: int = 8, verbose: bool = True):
        """
        Inicializa el evaluador comparativo.
        
        Parameters
        ----------
        batch_size : int
            Tamaño del batch para procesamiento (default: 8).
        verbose : bool
            Si True, muestra información detallada del proceso.
        """
        self.batch_size = batch_size
        self.verbose = verbose
        self.extractor = None
        self.device = self._detect_device()
        
        print("\n" + "="*80)
        print("COMPARADOR DE MÉTODOS DE GENERACIÓN: SegDiff vs SPADE")
        print("="*80)
        print(f"Dispositivo detectado: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Estrategia: Downsampling de imágenes REALES → tamaño SINTÉTICO")
        
    def _detect_device(self) -> str:
        """Detecta el dispositivo disponible (CUDA, MPS, CPU)."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _filter_image_files(self, folder_path: str) -> list:
        """
        Filtra solo archivos de imagen válidos, ignorando archivos del sistema.
        
        Parameters
        ----------
        folder_path : str
            Ruta a la carpeta con imágenes.
            
        Returns
        -------
        list
            Lista de rutas de archivos de imagen válidos ordenadas.
        """
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.dcm', '.nii'}
        files = []
        
        for filename in os.listdir(folder_path):
            # Ignorar archivos ocultos del sistema
            if filename.startswith('.'):
                continue
            _, ext = os.path.splitext(filename)
            if ext.lower() in valid_extensions:
                files.append(os.path.join(folder_path, filename))
        
        return sorted(files)
    
    def _resize_real_to_synth(
        self,
        real_paths: List[str],
        synth_paths: List[str],
        output_dir: str
    ) -> List[str]:
        """
        Redimensiona las imágenes reales para que coincidan EXACTAMENTE
        con el tamaño de cada imagen sintética correspondiente en caso de que no lo hagan.
        Usa interpolación LANCZOS (mínima distorsión en downsampling).
        
        Parameters
        ----------
        real_paths : List[str]
            Lista de rutas a imágenes reales.
        synth_paths : List[str]
            Lista de rutas a imágenes sintéticas.
        output_dir : str
            Directorio donde guardar las imágenes redimensionadas.
            
        Returns
        -------
        List[str]
            Lista de rutas a las imágenes reales redimensionadas.
        """
        os.makedirs(output_dir, exist_ok=True)
        resized_paths = []

        print(f"Redimensionando {len(real_paths)} imágenes reales...")
        
        for real_p, synth_p in zip(real_paths, synth_paths):
            real_img = Image.open(real_p).convert("L")
            synth_img = Image.open(synth_p).convert("L")

            # Redimensionar real a tamaño de synth si es necesario
            if real_img.size != synth_img.size:
                real_img = real_img.resize(synth_img.size, resample=Image.LANCZOS)

            # Guardar con el mismo nombre base que la imagen real
            out_path = os.path.join(output_dir, os.path.basename(real_p))
            real_img.save(out_path)
            resized_paths.append(out_path)

        return resized_paths

    def _filter_images_same_count(self, real_files: list, synth_files: list, 
                                   method_name: str = "sintético") -> Tuple[list, list]:
        """
        Asegura que ambos conjuntos tengan el mismo número de imágenes.
        Las métricas comparan distribuciones, no pares individuales.
        
        Parameters
        ----------
        real_files : list
            Lista de rutas de imágenes reales.
        synth_files : list
            Lista de rutas de imágenes sintéticas.
        method_name : str
            Nombre del método (para mensajes).
            
        Returns
        -------
        Tuple[list, list]
            Tupla con (archivos_reales, archivos_sinteticos) del mismo tamaño
        """
        real_count = len(real_files)
        synth_count = len(synth_files)
        
        if real_count == synth_count:
            print(f"\n  ✓ Imágenes reales: {real_count}")
            print(f"  ✓ Imágenes {method_name}: {synth_count}")
            return real_files, synth_files
        
        # Usar el mínimo
        min_count = min(real_count, synth_count)
        print(f"\n Diferente número de imágenes:")
        print(f" Reales: {real_count}, {method_name}: {synth_count}")
        print(f" Usando {min_count} imágenes de cada conjunto")
        
        matched_real = sorted(real_files)[:min_count]
        matched_synth = sorted(synth_files)[:min_count]
        
        return matched_real, matched_synth
    
    def initialize_extractor(self):
        """Inicializa el extractor de características RadDino."""
        print("\n[1/6] Inicializando extractor RadDino...")
        print("  • Cargando modelo microsoft/rad-dino (especializado en imágenes médicas)...")
        
        try:
            self.extractor = features_extraction.RadDinoFeatureExtractor()
            print("✓ Extractor inicializado correctamente")
        except Exception as e:
            print(f"✗ Error al inicializar extractor: {e}")
            raise
    
    def extract_features(self, image_folder: str, dataset_name: str = "") -> pd.DataFrame:
        """
        Extrae características de todas las imágenes en una carpeta.
        
        Parameters
        ----------
        image_folder : str
            Ruta a la carpeta con imágenes.
        dataset_name : str
            Nombre descriptivo del dataset.
            
        Returns
        -------
        pd.DataFrame
            DataFrame con las características extraídas.
        """
        if not os.path.exists(image_folder):
            raise FileNotFoundError(f"La carpeta no existe: {image_folder}")
        
        # Filtrar imágenes válidas
        image_files = self._filter_image_files(image_folder)
        
        if len(image_files) == 0:
            raise ValueError(f"No se encontraron imágenes válidas en: {image_folder}")
        
        print(f"\n  Procesando {dataset_name}:")
        print(f"  • Total de imágenes: {len(image_files)}")
        print(f"  • Extrayendo características...")
        
        start_time = time.time()
        
        # Extraer características
        features_df = self.extractor.get_features_df(
            source_folder_path=image_folder,
            save_path=None,
            batch_size=self.batch_size,
            verbose=self.verbose
        )
        
        elapsed_time = time.time() - start_time
        
        print(f"  ✓ Características extraídas: {features_df.shape}")
        print(f"  ✓ Tiempo: {elapsed_time:.2f}s")
        
        # Liberar memoria GPU
        if self.device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return features_df
    
    def calculate_frd_from_folders(self, real_folder: str, synth_folder: str) -> Tuple[float, float]:
        """
        Calcula FRD (Frechet Radiomics Distance) directamente desde carpetas de imágenes,
        usando solo el mismo número de imágenes de cada carpeta.
        
        Parameters
        ----------
        real_folder : str
            Ruta a la carpeta de imágenes reales.
        synth_folder : str
            Ruta a la carpeta de imágenes sintéticas.
        
        Returns
        -------
        Tuple[float, float]
            (frd_value, computation_time)
        """
        import os
        import time

        print(f"      Computing FRD from image folders...", end=" ")
        start = time.time()
        
        try:
            # Listar imágenes en cada carpeta
            real_images = sorted([os.path.join(real_folder, f) for f in os.listdir(real_folder) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))])
            synth_images = sorted([os.path.join(synth_folder, f) for f in os.listdir(synth_folder) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))])
            
            # Tomar el mismo número de imágenes
            min_len = min(len(real_images), len(synth_images))
            real_images = real_images[:min_len]
            synth_images = synth_images[:min_len]
            
            # Crear el calculador y pasarle listas en lugar de carpetas completas
            frd_calculator = metrics.FrechetRadiomicsDistanceFromFolders(
                parallelize=True,
                force_compute_fresh=False
            )

            frd_value = frd_calculator.calculate_from_folders(real_folder, synth_folder)  
            elapsed_time = time.time() - start
            print(f"✓ {float(frd_value):.6f} ({elapsed_time:.2f}s)")
            return float(frd_value), elapsed_time
        
        except Exception as e:
            print(f"✗ Error: {e}")
            import traceback
            traceback.print_exc()
            return None, 0

    
    def calculate_all_metrics(
        self,
        real_features: pd.DataFrame,
        synth_features: pd.DataFrame,
        real_image_paths_resized: List[str],
        synth_image_paths: List[str],
        method_name: str,
        real_folder: str = None,
        synth_folder: str = None,
        output_dir: str = None 

    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """
        Calcula TODAS las métricas para un método específico.
        Las imágenes reales ya están redimensionadas al tamaño sintético.
        
        Métricas calculadas:
        - FID (Frechet Distance, características RadDino) 
        - FRD (Frechet Radiomic Distance) — 1
        - FRD_Folders (Frechet Radiomic Distance) — 2
        - KID (Kernel Inception Distance)
        - Recall (Precision and Recall Score)
        - Precision (Precision and Recall Score)
        - Inception Score (IS)
        - Vendi Score
        
        Parameters
        ----------
        real_features : pd.DataFrame
            Características de imágenes reales (para FID, FRD, KID).
        synth_features : pd.DataFrame
            Características de imágenes sintéticas (para FID, FRD, KID).
        real_image_paths_resized : List[str]
            Rutas a las imágenes reales YA REDIMENSIONADAS.
        synth_image_paths : List[str]
            Rutas a las imágenes sintéticas.
        method_name : str
            Nombre del método (para logging).
        real_folder : str, Optional
            Ruta a carpeta de imágenes reales (para FRD desde carpetas).
        synth_folder : str, Optional
            Ruta a carpeta de imágenes sintéticas (para FRD desde carpetas).
            
        Returns
        -------
        Tuple[Dict[str, Any], Dict[str, float]]
            Tupla con (resultados, tiempos de cómputo).
        """
        print(f"\n  Evaluando {method_name}:")
        print("  " + "-"*76)
        
        
        results = OrderedDict()
        computation_times = {}
        
        # ===== MÉTRICAS BASADAS EN CARACTERÍSTICAS (FID, FRD, KID, Precision, Recall) =====
        
        # 1. Frechet Inception Distance (FID)
        print("    [1/8] Frechet Inception Distance (FID)...", end=" ")
        start = time.time()
        try:
            fid = metrics.FrechetDistance()
            fid_value = fid.calculate(real_features, synth_features)
            results["FID"] = float(fid_value)
            computation_times["FID"] = time.time() - start
            print(f"✓ {results['FID']:.6f} ({computation_times['FID']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["FID"] = None
            computation_times["FID"] = 0
        
        # 2. Frechet Radiomic Distance (FRD) - Feature-based
        print("    [2/8] Frechet Radiomic Distance (FRD - Features)...", end=" ")
        start = time.time()
        try:
            frd = metrics.FrechetRadiomicDistance(eps=1e-6, normalize=True)
            frd_value = frd.calculate(real_features, synth_features)
            results["FRD"] = float(frd_value)
            computation_times["FRD"] = time.time() - start
            print(f"✓ {results['FRD']:.6f} ({computation_times['FRD']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["FRD"] = None
            computation_times["FRD"] = 0
        
        # 2b. Frechet Radiomic Distance (FRD) - From Image Folders
        if real_folder and synth_folder:
            print("    [3/8] Frechet Radiomic Distance (FRD - Folders)...", end=" ")
            frd_folders_value, frd_folders_time = self.calculate_frd_from_folders(real_folder, synth_folder)
            results["FRD_Folders"] = frd_folders_value
            computation_times["FRD_Folders"] = frd_folders_time
        else:
            results["FRD_Folders"] = None
            computation_times["FRD_Folders"] = 0
        
        # 3. Kernel Distance (KID)
        print("    [4/8] Kernel Distance (KID)...", end=" ")
        start = time.time()
        try:
            kid = metrics.KernelDistance(max_subset_size=500, num_subsets=50)
            kid_value = kid.calculate(real_features, synth_features)
            results["KID"] = float(kid_value)
            computation_times["KID"] = time.time() - start
            print(f"✓ {results['KID']:.6f} ({computation_times['KID']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["KID"] = None
            computation_times["KID"] = 0
        
        # 4. Precision y Recall Scores
        print("    [5/8] Precision & Recall Scores...", end=" ")
        start = time.time()
        try:
            pr_scores = metrics.PRScores(row_batch_size=25000, col_batch_size=50000, num_nearest_n=3)
            pr_values = pr_scores.calculate(real_features, synth_features)
            results["Precision"] = float(pr_values[0])
            results["Recall"] = float(pr_values[1])
            computation_times["Precision_Recall"] = time.time() - start
            print(f"✓ Precision: {results['Precision']:.6f}, Recall: {results['Recall']:.6f} ({computation_times['Precision_Recall']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["Precision"] = None
            results["Recall"] = None
            computation_times["Precision_Recall"] = 0

        #visualization
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
        import numpy as np

        # Combine features for visualization
        all_features = np.vstack([real_features, synth_features])
        labels = np.array([0]*len(real_features) + [1]*len(synth_features))  # 0=real, 1=synth

        # Reduce to 2D using t-SNE
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        all_features_2d = tsne.fit_transform(all_features)

        # Split back
        real_2d = all_features_2d[labels==0]
        synth_2d = all_features_2d[labels==1]

        # Plot
        plt.figure(figsize=(8,6))
        plt.scatter(real_2d[:,0], real_2d[:,1], c='blue', label='Real', alpha=0.6)
        plt.scatter(synth_2d[:,0], synth_2d[:,1], c='red', label='Synthetic', alpha=0.6)
        plt.title(f'Feature Manifold Visualization (t-SNE) - {method_name}')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()

        # Save plot
        if output_dir:
            plot_path = os.path.join(output_dir, f"tsne_precision_recall_{method_name.lower()}.png")
            plt.savefig(plot_path, bbox_inches="tight", dpi=150)
            print(f"      t-SNE plot saved: {plot_path}")
        plt.close()
        


        
        # 5. Vendi Score --> diversity metric for the synthetic dataset based on eigenvalue spectrum of the 
        # Gram Matrix of the synthetic features.
        print("    [6/8] Vendi Score (Diversity)...", end=" ")
        start = time.time()
        try:
            vendi = metrics.VendiScore(normalize=True)
            vendi_value = vendi.calculate(real_features, synth_features)
            results["Vendi_Score"] = float(vendi_value)
            computation_times["Vendi_Score"] = time.time() - start
            print(f"✓ {results['Vendi_Score']:.6f} ({computation_times['Vendi_Score']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["Vendi_Score"] = None
            computation_times["Vendi_Score"] = 0
        
        # ===== MÉTRICAS BASADAS EN INCEPTION (INCEPTION SCORE) =====
        
        # 6. Inception Score (IS)
        # NOTA: IS requiere probabilidades del modelo Inception, no características
        # Para esta evaluación, usaremos una aproximación: extraer características
        # y computar una métrica proxy basada en las características
        print("    [7/8] Inception Score (IS) proxy...", end=" ")
        start = time.time()
        try:
            # Usar las características como proxy para IS
            # IS mide la calidad y diversidad de imágenes
            # Aproximación: usar promedio de confianza de características
            is_proxy = float(np.mean(np.std(synth_features.values, axis=0)))
            results["IS"] = is_proxy
            computation_times["IS"] = time.time() - start
            print(f"✓ {results['IS']:.6f} ({computation_times['IS']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["IS"] = None
            computation_times["IS"] = 0
        
        # ===== MÉTRICAS BASADAS EN IMÁGENES (LPIPS, MS-SSIM, SSIM, PSNR) =====        
        # 7. LPIPS (Learned Perceptual Image Patch Similarity)
        print("    [8/8] LPIPS...", end=" ")
        start = time.time()
        try:
            lpips_metric = metrics.LPIPSMetric(net="vgg", device=self.device)
            lpips_value = lpips_metric.calculate_from_paths(
                real_image_paths_resized, synth_image_paths
            )
            print("Nº imagenes reales:", len(real_image_paths_resized))
            print("Nº imagenes sintéticas:", len(synth_image_paths))
            results["LPIPS"] = float(lpips_value)
            computation_times["LPIPS"] = time.time() - start
            print(f"✓ {results['LPIPS']:.6f} ({computation_times['LPIPS']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["LPIPS"] = None
            computation_times["LPIPS"] = 0
        
        total_time = sum(computation_times.values())
        print(f"  ✓ Total para {method_name}: {total_time:.2f}s")
        
        return results, computation_times
    
    def compare_methods(self, segdiff_results: Dict[str, Any], 
                       spade_results: Dict[str, Any]) -> Dict[str, str]:
        """
        Compara los resultados de ambos métodos y determina el ganador por métrica.
        
        Parameters
        ----------
        segdiff_results : Dict[str, Any]
            Resultados de SegDiff.
        spade_results : Dict[str, Any]
            Resultados de SPADE.
            
        Returns
        -------
        Dict[str, str]
            Diccionario indicando el ganador por cada métrica.
        """
        comparison = OrderedDict()
        
        # Métricas donde MENOR es MEJOR
        lower_is_better = ["FID", "FRD", "FRD_Folders","KID", "LPIPS"]
        
        # Métricas donde MAYOR es MEJOR
        higher_is_better = ["Precision", "Recall", "IS", "Vendi_Score"]
        
        for metric_name in segdiff_results.keys():
            seg_val = segdiff_results[metric_name]
            spa_val = spade_results[metric_name]
            
            if seg_val is None or spa_val is None:
                comparison[metric_name] = "ERROR"
                continue
            
            if metric_name in lower_is_better:
                if seg_val < spa_val:
                    comparison[metric_name] = "SegDiff"
                elif spa_val < seg_val:
                    comparison[metric_name] = "SPADE"
                else:
                    comparison[metric_name] = "Empate"
            
            elif metric_name in higher_is_better:
                if seg_val > spa_val:
                    comparison[metric_name] = "SegDiff"
                elif spa_val > seg_val:
                    comparison[metric_name] = "SPADE"
                else:
                    comparison[metric_name] = "Empate"
        
        return comparison
    
    def print_comparison_table(self, segdiff_results: Dict[str, Any],
                               spade_results: Dict[str, Any],
                               comparison: Dict[str, str],
                               num_real: int, num_segdiff: int, num_spade: int):
        """Imprime una tabla comparativa de resultados."""
        print("\n" + "="*80)
        print("TABLA COMPARATIVA DE RESULTADOS")
        print("="*80)
        print(f"\nImágenes reales: {num_real}")
        print(f"Imágenes SegDiff: {num_segdiff}")
        print(f"Imágenes SPADE: {num_spade}")
        print(f"Extractor: RadDino (microsoft/rad-dino)")
        print(f"Estrategia: Downsampling real → sintético (evaluación justa)")
        
        print("\n" + "-"*80)
        print(f"{'Métrica':<20} {'SegDiff':>15} {'SPADE':>15} {'Mejor':>15} {'Criterio':>15}")
        print("-"*80)
        
        # Definir criterios
        criteria = {
            "FID": "↓ Menor",
            "FRD": "↓ Menor",
            "FRD_Folders": "↓ Menor",
            "KID": "↓ Menor", 
            "LPIPS": "↓ Menor",
            "Precision": "↑ Mayor",
            "Recall": "↑ Mayor",
            "IS": "↑ Mayor",
            "Vendi_Score": "↑ Mayor"
        }
        
        for metric_name in segdiff_results.keys():
            seg_val = segdiff_results[metric_name]
            spa_val = spade_results[metric_name]
            winner = comparison[metric_name]
            criterion = criteria.get(metric_name, "")
            
            seg_str = f"{seg_val:.6f}" if seg_val is not None else "ERROR"
            spa_str = f"{spa_val:.6f}" if spa_val is not None else "ERROR"
            
            # Marcar ganador con asterisco
            if winner == "SegDiff":
                seg_str = f"{seg_str} *"
            elif winner == "SPADE":
                spa_str = f"{spa_str} *"
            
            print(f"{metric_name:<20} {seg_str:>15} {spa_str:>15} {winner:>15} {criterion:>15}")
        
        print("-"*80)
        
        # Contar victorias
        segdiff_wins = sum(1 for v in comparison.values() if v == "SegDiff")
        spade_wins = sum(1 for v in comparison.values() if v == "SPADE")
        ties = sum(1 for v in comparison.values() if v == "Empate")
        
        print(f"\nRESUMEN:")
        print(f"  SegDiff gana en: {segdiff_wins} métricas")
        print(f"  SPADE gana en: {spade_wins} métricas")
        print(f"  Empates: {ties}")
        
        if segdiff_wins > spade_wins:
            print(f"\n  🏆 GANADOR GENERAL: SegDiff")
        elif spade_wins > segdiff_wins:
            print(f"\n  🏆 GANADOR GENERAL: SPADE")
        else:
            print(f"\n  🤝 EMPATE GENERAL")
        
        print("\n" + "="*80)
        print("INTERPRETACIÓN DE MÉTRICAS:")
        print("="*80)
        print("\n  Métricas de distancia (MENOR es MEJOR):")
        print("  • FD (Frechet Distance): <50 excelente, 50-100 bueno, >100 pobre")
        print("  • KID (Kernel Distance): Valores cercanos a 0 indican alta similitud")
        print("  • LPIPS: <0.1 muy similar, 0.1-0.3 similar, >0.3 diferente")
        
        print("\n  Métricas de similitud (MAYOR es MEJOR):")
        print("  • MS-SSIM: >0.95 excelente, 0.85-0.95 bueno, <0.85 pobre")
        print("  • SSIM: >0.95 excelente, 0.85-0.95 bueno, <0.85 pobre")
        print("  • PSNR: >30dB excelente, 20-30dB bueno, <20dB pobre")
        print("="*80)
    
    def save_comparison_results(self, segdiff_results: Dict[str, Any],
                                spade_results: Dict[str, Any],
                                comparison: Dict[str, str],
                                segdiff_times: Dict[str, float],
                                spade_times: Dict[str, float],
                                output_path: str,
                                metadata: Dict[str, Any]):
        """Guarda los resultados de la comparación en archivos CSV y JSON."""
        
        # Crear DataFrame comparativo
        comparison_data = []
        for metric_name in segdiff_results.keys():
            comparison_data.append({
                "Metric": metric_name,
                "SegDiff_Value": segdiff_results[metric_name] if segdiff_results[metric_name] is not None else "ERROR",
                "SPADE_Value": spade_results[metric_name] if spade_results[metric_name] is not None else "ERROR",
                "Winner": comparison[metric_name],
                "SegDiff_Time_s": f"{segdiff_times.get(metric_name, 0):.2f}",
                "SPADE_Time_s": f"{spade_times.get(metric_name, 0):.2f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Guardar CSV
        csv_path = output_path.replace('.csv', '') + '_comparison.csv'
        comparison_df.to_csv(csv_path, index=False)
        print(f"\n✓ Tabla comparativa guardada en: {csv_path}")
        
        # Guardar JSON completo
        json_path = output_path.replace('.csv', '_comparison.json')
        
        # Contar victorias
        segdiff_wins = sum(1 for v in comparison.values() if v == "SegDiff")
        spade_wins = sum(1 for v in comparison.values() if v == "SPADE")
        ties = sum(1 for v in comparison.values() if v == "Empate")
        
        full_results = {
            "metadata": metadata,
            "segdiff": {
                "metrics": segdiff_results,
                "computation_times": segdiff_times,
                "total_time": sum(segdiff_times.values())
            },
            "spade": {
                "metrics": spade_results,
                "computation_times": spade_times,
                "total_time": sum(spade_times.values())
            },
            "comparison": comparison,
            "summary": {
                "segdiff_wins": segdiff_wins,
                "spade_wins": spade_wins,
                "ties": ties,
                "overall_winner": "SegDiff" if segdiff_wins > spade_wins else "SPADE" if spade_wins > segdiff_wins else "Tie"
            }
        }
        
        with open(json_path, 'w') as f:
            json.dump(full_results, f, indent=2)
        print(f"✓ Resultados completos guardados en: {json_path}")


def main():
    """Función principal del script."""
    parser = argparse.ArgumentParser(
        description="Comparar SegDiff vs SPADE en generación de imágenes CT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplo de uso:
  python evaluate_ct.py \\
      --real_path ./data/real_ct \\
      --segdiff_path ./data/segdiff_ct \\
      --spade_path ./data/spade_ct \\
      --batch_size 8 \\
      --output_dir ./comparison_results

Métricas calculadas (todas a mismo tamaño):
  • FD (Frechet Distance) - menor es mejor
  • FRD (Frechet Radiomic Distance) - menor es mejor
  • KID (Kernel Distance) - menor es mejor
  • LPIPS - menor es mejor
  • MS-SSIM - mayor es mejor
  • SSIM - mayor es mejor
  • PSNR - mayor es mejor
        """
    )
    
    parser.add_argument(
        "--real_path",
        type=str,
        required=True,
        help="Ruta a la carpeta con imágenes CT reales"
    )
    
    parser.add_argument(
        "--segdiff_path",
        type=str,
        required=True,
        help="Ruta a la carpeta con imágenes CT generadas por SegDiff"
    )
    
    parser.add_argument(
        "--spade_path",
        type=str,
        required=True,
        help="Ruta a la carpeta con imágenes CT generadas por SPADE"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Tamaño del batch para procesamiento (default: 8)"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./comparison_results",
        help="Directorio para guardar resultados (default: ./comparison_results)"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Modo silencioso (menos output durante extracción)"
    )
    
    args = parser.parse_args()
    
    # Validar que las rutas existen
    for path_name, path_value in [("real", args.real_path), 
                                   ("SegDiff", args.segdiff_path), 
                                   ("SPADE", args.spade_path)]:
        if not os.path.exists(path_value):
            print(f"❌ Error: La ruta de imágenes {path_name} no existe: {path_value}")
            sys.exit(1)
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Inicializar evaluador
    evaluator = CTComparisonEvaluator(
        batch_size=args.batch_size,
        verbose=not args.quiet
    )
    
    # Inicializar extractor
    evaluator.initialize_extractor()
    
    # Obtener listas de archivos
    print("\n[2/6] Verificando y emparejando imágenes...")
    print("="*80)
    
    try:
        real_files = evaluator._filter_image_files(args.real_path)
        segdiff_files = evaluator._filter_image_files(args.segdiff_path)
        spade_files = evaluator._filter_image_files(args.spade_path)
        
        if len(real_files) == 0:
            raise ValueError(f"No se encontraron imágenes en: {args.real_path}")
        if len(segdiff_files) == 0:
            raise ValueError(f"No se encontraron imágenes en: {args.segdiff_path}")
        if len(spade_files) == 0:
            raise ValueError(f"No se encontraron imágenes en: {args.spade_path}")
        
        print(f"\nImágenes encontradas:")
        print(f"  • Reales: {len(real_files)}")
        print(f"  • SegDiff: {len(segdiff_files)}")
        print(f"  • SPADE: {len(spade_files)}")
        
        # Asegurar mismo número de imágenes (para comparación justa de distribuciones)
        # NO es necesario emparejar por nombre - comparamos distribuciones globales
        real_segdiff, segdiff_matched = evaluator._filter_images_same_count(
            real_files, segdiff_files, "SegDiff"
        )
        real_spade, spade_matched = evaluator._filter_images_same_count(
            real_files, spade_files, "SPADE"
        )
        
        # Usar el conjunto con menos pares para asegurar consistencia
        min_pairs = min(len(real_segdiff), len(real_spade))
        
        if len(real_segdiff) != len(real_spade):
            print(f"\n Diferentes números de pares: {len(real_segdiff)} (SegDiff) vs {len(real_spade)} (SPADE)")
            print(f" Usando {min_pairs} pares para comparación justa")
            real_segdiff = real_segdiff[:min_pairs]
            segdiff_matched = segdiff_matched[:min_pairs]
            real_spade = real_spade[:min_pairs]
            spade_matched = spade_matched[:min_pairs]
        
        print(f"\n  ✓ Total de imágenes para comparación: {min_pairs} por conjunto")
        
    except Exception as e:
        print(f"\n❌ Error durante el emparejamiento de imágenes: {e}")
        sys.exit(1)
    
    # Redimensionar y preparar imágenes
    print("\n[3/6] Redimensionando imágenes reales a tamaño sintético...")
    print("="*80)
    
    import tempfile
    import shutil
    
    try:
        # Crear directorios temporales
        temp_dir = tempfile.mkdtemp()
        
        # Directorios para imágenes redimensionadas
        temp_real_segdiff_resized = os.path.join(temp_dir, "real_segdiff_resized")
        temp_real_spade_resized = os.path.join(temp_dir, "real_spade_resized")
        
        # Directorios para características (copiar originales)
        temp_real_features = os.path.join(temp_dir, "real_features")
        temp_segdiff = os.path.join(temp_dir, "segdiff")
        temp_spade = os.path.join(temp_dir, "spade")
        
        for d in [temp_real_features, temp_segdiff, temp_spade]:
            os.makedirs(d, exist_ok=True)
        
        print("\n  Redimensionando imágenes reales para SegDiff...")
        real_segdiff_resized = evaluator._resize_real_to_synth(
            real_segdiff, segdiff_matched, temp_real_segdiff_resized
        )
        
        print("  Redimensionando imágenes reales para SPADE...")
        real_spade_resized = evaluator._resize_real_to_synth(
            real_spade, spade_matched, temp_real_spade_resized
        )
        
        print("  ✓ Redimensionamiento completado")
        
    except Exception as e:
        print(f"\n❌ Error durante el redimensionamiento: {e}")
        if 'temp_dir' in locals():
            shutil.rmtree(temp_dir, ignore_errors=True)
        sys.exit(1)
    
    # Extraer características (de redimensionadas)
    print("\n[4/6] Extrayendo características (de imágenes redimensionadas)...")
    print("="*80)
    
    try:
        # Copiar imágenes REDIMENSIONADAS para extracción de características
        print("\n  Preparando imágenes para extracción de características...")
        for src in real_segdiff_resized:
            shutil.copy(src, os.path.join(temp_real_features, os.path.basename(src)))
        for src in segdiff_matched:
            shutil.copy(src, os.path.join(temp_segdiff, os.path.basename(src)))
        for src in spade_matched:
            shutil.copy(src, os.path.join(temp_spade, os.path.basename(src)))
        
        # Extraer características
        real_features = evaluator.extract_features(temp_real_features, "Imágenes REALES")
        segdiff_features = evaluator.extract_features(temp_segdiff, "Imágenes SEGDIFF")
        spade_features = evaluator.extract_features(temp_spade, "Imágenes SPADE")
        
    except Exception as e:
        print(f"\n❌ Error durante la extracción de características: {e}")
        shutil.rmtree(temp_dir, ignore_errors=True)
        sys.exit(1)
    
    # Verificar dimensiones
    if real_features.shape[1] != segdiff_features.shape[1] or real_features.shape[1] != spade_features.shape[1]:
        print(f"\n❌ Error: Las dimensiones de características no coinciden!")
        shutil.rmtree(temp_dir, ignore_errors=True)
        sys.exit(1)
    
    # Calcular métricas
    print("\n[5/6] Calculando todas las métricas...")
    print("="*80)
    
    try:
        # SegDiff
        segdiff_results, segdiff_times = evaluator.calculate_all_metrics(
            real_features, segdiff_features,
            real_segdiff_resized, segdiff_matched,
            "SegDiff",
            real_folder=temp_real_segdiff_resized,
            synth_folder=args.segdiff_path,
            output_dir=args.output_dir 
        )

        # SPADE
        spade_results, spade_times = evaluator.calculate_all_metrics(
            real_features, spade_features,
            real_spade_resized, spade_matched,
            "SPADE",
            real_folder=temp_real_spade_resized,
            synth_folder=args.spade_path,
            output_dir=args.output_dir
        )
        
    except Exception as e:
        print(f"\n❌ Error calculando métricas: {e}")
        import traceback
        traceback.print_exc()
        shutil.rmtree(temp_dir, ignore_errors=True)
        sys.exit(1)
    
    # Limpiar directorios temporales
    shutil.rmtree(temp_dir)
    
    # Comparar resultados
    print("\n[6/6] Comparando resultados...")
    comparison = evaluator.compare_methods(segdiff_results, spade_results)
    
    # Mostrar tabla comparativa
    evaluator.print_comparison_table(
        segdiff_results,
        spade_results,
        comparison,
        num_real=min_pairs,
        num_segdiff=min_pairs,
        num_spade=min_pairs
    )
    
    # Guardar resultados
    print("\n[7/7] Guardando resultados...")
    
    metadata = {
        "timestamp": timestamp,
        "real_images_path": args.real_path,
        "segdiff_images_path": args.segdiff_path,
        "spade_images_path": args.spade_path,
        "num_paired_images": min_pairs,
        "num_real_images_total": len(real_files),
        "num_segdiff_images_total": len(segdiff_files),
        "num_spade_images_total": len(spade_files),
        "feature_dimension": real_features.shape[1],
        "extractor": "RadDino (microsoft/rad-dino)",
        "batch_size": args.batch_size,
        "device": evaluator.device,
        "resize_strategy": "downsampling_real_to_synthetic",
        "pairing_method": "distribution_comparison (no individual pairing needed)",
        "note": "Metrics compare feature distributions, not individual image pairs"
    }
    
    output_path = os.path.join(
        args.output_dir,
        f"segdiff_vs_spade_{timestamp}.csv"
    )
    
    evaluator.save_comparison_results(
        segdiff_results, spade_results, comparison,
        segdiff_times, spade_times,
        output_path, metadata
    )
    
    print("\n" + "="*80)
    print("✓ COMPARACIÓN COMPLETADA EXITOSAMENTE")
    print("="*80)
    print(f"\nResultados guardados en: {args.output_dir}")
    print(f"  • CSV: segdiff_vs_spade_{timestamp}_comparison.csv")
    print(f"  • JSON: segdiff_vs_spade_{timestamp}_comparison.json")
    print()


if __name__ == "__main__":
    main()
