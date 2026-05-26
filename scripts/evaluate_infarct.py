"""
Script para comparar la calidad de imágenes CT sintéticas en una REGIÓN ESPECÍFICA
usando máscaras RGB para identificar la región de interés.

Visualización mostrando:
1. Imagen completa con overlay de ROI (región resaltada)
2. ROI extraída que realmente se analiza
3. Comparación lado a lado de Real, SegDiff y SPADE

Este script evalúa y compara SegDiff vs SPADE usando múltiples métricas de similitud
SOLO en la región de interés marcada con el color (179, 38, 38) en las máscaras RGB.

Métricas calculadas:
- Frechet Distance (FD)
- LPIPS (Learned Perceptual Image Patch Similarity)
- MS-SSIM (Multi-Scale Structural Similarity)
- SSIM (Structural Similarity Index)
- PSNR (Peak Signal-to-Noise Ratio)
- Kernel Distance (KID)

Autor: Jana Casaú Pueyo (versión con visualización mejorada)
Fecha: 2025
"""

import argparse
import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, Tuple, List, Optional
import pandas as pd
import numpy as np
import torch
from collections import OrderedDict
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Rectangle


# Importar módulos de synthval
try:
    import synthval.features_extraction as features_extraction
    import synthval.metrics as metrics
except ImportError as e:
    print(f"❌ Error: No se pudieron importar los módulos de synthval: {e}")
    print("Asegúrate de que el paquete 'synthval' está instalado y en el PYTHONPATH.")
    sys.exit(1)


class RegionExtractor:
    """Clase para extraer regiones específicas de imágenes usando máscaras RGB."""
    
    def __init__(self, region_color: Tuple[int, int, int] = (179, 38, 38), tolerance: int = 5):
        """
        Inicializa el extractor de regiones.
        
        Parameters
        ----------
        region_color : Tuple[int, int, int]
            Color RGB que marca la región de interés en la máscara.
        tolerance : int
            Tolerancia en valores RGB para considerar un píxel como parte de la región.
        """
        self.region_color = np.array(region_color)
        self.tolerance = tolerance
        
    def load_mask(self, mask_path: str) -> np.ndarray:
        """
        Carga una máscara RGB y crea una máscara binaria de la región de interés.
        
        Parameters
        ----------
        mask_path : str
            Ruta a la imagen de máscara RGB.
            
        Returns
        -------
        np.ndarray
            Máscara binaria (True donde está la región de interés).
        """
        mask_rgb = np.array(Image.open(mask_path).convert('RGB'))
        color_diff = np.abs(mask_rgb - self.region_color)
        region_mask = np.all(color_diff <= self.tolerance, axis=2)
        return region_mask
    
    def extract_region(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Extrae la región de interés de una imagen usando una máscara binaria.
        
        Parameters
        ----------
        image : np.ndarray
            Imagen de entrada (H, W) o (H, W, C).
        mask : np.ndarray
            Máscara binaria (H, W) indicando la región de interés.
            
        Returns
        -------
        np.ndarray
            Imagen con solo la región de interés (resto en negro/0).
        """
        if len(image.shape) == 2: #Comprueba si la imagen es 2D (escala de grises)
            extracted = np.where(mask, image, 0) #donde true, conservar pixel, sino 0
        else:
            extracted = np.where(mask[:, :, np.newaxis], image, 0)
        return extracted #imagen solo con la ROI visible
    
    def save_extraction_example(self, original: np.ndarray, mask: np.ndarray, 
                                extracted: np.ndarray, save_dir: str, name: str) -> str:
        """
        Guarda una visualización del proceso de extracción de región.
        
        Crea una imagen compuesta mostrando:
        1. Imagen completa con overlay (región de infarto resaltada en rojo)
        2. ROI extraída y recortada (la que realmente se analiza)
        
        Parameters
        ----------
        original : np.ndarray
            Imagen original completa
        mask : np.ndarray
            Máscara binaria de la región
        extracted : np.ndarray
            Imagen con región extraída
        save_dir : str
            Directorio donde guardar
        name : str
            Nombre del archivo
            
        Returns
        -------
        str
            Ruta al archivo guardado
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Convertir a formato adecuado para visualización
        if len(original.shape) == 2:
            img_display = original
            ext_display = extracted
        else:
            if original.shape[2] == 3:
                img_display = np.mean(original, axis=2)
                ext_display = np.mean(extracted, axis=2)
            else:
                img_display = original[:, :, 0]
                ext_display = extracted[:, :, 0]
        
        # Normalizar a 0-1 si es necesario
        if img_display.max() > 1:
            img_display = img_display / 255.0
        if ext_display.max() > 1:
            ext_display = ext_display / 255.0
        
        # Crear figura con 2 subplots y más espacio arriba
        fig = plt.figure(figsize=(12, 5.5))
        gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.2, top=0.85)
        
        # 1. Imagen completa con overlay
        ax1 = fig.add_subplot(gs[0, 0])
        img_rgb = np.stack([img_display, img_display, img_display], axis=2)
        overlay = img_rgb.copy()
        overlay[mask, 0] = np.clip(overlay[mask, 0] + 0.4, 0, 1)
        overlay[mask, 1] = overlay[mask, 1] * 0.6
        overlay[mask, 2] = overlay[mask, 2] * 0.6
        
        ax1.imshow(overlay)
        ax1.set_title('Full Image with ROI Overlay\n(Infarct region in red)', 
                      fontsize=10, fontweight='bold', pad=10)
        ax1.axis('off')
        
        # Añadir recuadro alrededor de la ROI
        try:
            y_min, y_max, x_min, x_max = self.get_bounding_box(mask)
            rect = Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                           linewidth=2, edgecolor='yellow', facecolor='none',
                           linestyle='--')
            ax1.add_patch(rect)
        except:
            pass
        
        # 2. ROI extraída
        ax2 = fig.add_subplot(gs[0, 1])
        try:
            y_min, y_max, x_min, x_max = self.get_bounding_box(mask)
            roi_cropped = ext_display[y_min:y_max, x_min:x_max]
            ax2.imshow(roi_cropped, cmap='gray')
            ax2.set_title(f'Extracted ROI (Analyzed Region)\nSize: {roi_cropped.shape[1]}x{roi_cropped.shape[0]} px', 
                         fontsize=10, fontweight='bold', pad=10)
        except:
            ax2.imshow(ext_display, cmap='gray')
            ax2.set_title('Extracted ROI (Analyzed Region)', 
                         fontsize=10, fontweight='bold', pad=10)
        
        ax2.axis('off')
   
        
        # Guardar
        output_path = os.path.join(save_dir, f"{name}_extraction.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', pad_inches=0.3)
        plt.close()
        
        return output_path
    
    def get_bounding_box(self, mask: np.ndarray) -> Tuple[int, int, int, int]:
        """Calcula el bounding box de la región de interés."""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if not rows.any() or not cols.any():
            raise ValueError("La máscara no contiene ningún píxel de la región de interés")
        
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        
        return y_min, y_max + 1, x_min, x_max + 1
    
    def crop_to_region(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Recorta la imagen y la máscara al bounding box de la región de interés."""
        y_min, y_max, x_min, x_max = self.get_bounding_box(mask)
        
        if len(image.shape) == 2:
            cropped_image = image[y_min:y_max, x_min:x_max]
        else:
            cropped_image = image[y_min:y_max, x_min:x_max, :]
        
        cropped_mask = mask[y_min:y_max, x_min:x_max]
        
        return cropped_image, cropped_mask


class CTRegionComparisonEvaluator:
    """Clase para comparar dos métodos de generación de imágenes CT en regiones específicas."""
    
    def __init__(self, region_color: Tuple[int, int, int] = (179, 38, 38),
                 batch_size: int = 8, verbose: bool = True):
        """Inicializa el evaluador comparativo de regiones."""
        self.batch_size = batch_size
        self.verbose = verbose
        self.extractor = None
        self.device = self._detect_device()
        self.region_extractor = RegionExtractor(region_color=region_color)
        
        print("\n" + "="*80)
        print("COMPARADOR DE MÉTODOS (REGIÓN ESPECÍFICA): SegDiff vs SPADE")
        print("="*80)
        print(f"Dispositivo detectado: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Color de región de interés: RGB{region_color}")
        print(f"Estrategia: Evaluación solo en región marcada en máscaras")
        
    def _detect_device(self) -> str:
        """Detecta el dispositivo disponible (CUDA, MPS, CPU)."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _filter_image_files(self, folder_path: str) -> list:
        """Filtra solo archivos de imagen válidos."""
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.dcm', '.nii'}
        files = []
        
        for filename in os.listdir(folder_path):
            full_path = os.path.join(folder_path, filename)
            
            if os.path.isdir(full_path) or filename.startswith('.'):
                continue
            
            _, ext = os.path.splitext(filename)
            if ext.lower() in valid_extensions:
                files.append(full_path)
        
        return sorted(files)
    
    def _extract_and_save_region(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        output_dir: str,
        crop_to_bbox: bool = True,
        save_examples: bool = True,
        num_examples: int = 5,
        examples_dir: Optional[str] = None,
        method_name: str = "images"
    ) -> Tuple[List[str], Dict[str, Any], List[str]]:
        """
        Extrae la región de interés de cada imagen y guarda el resultado.
        
        Returns
        -------
        Tuple[List[str], Dict[str, Any], List[str]]
            (rutas_imagenes_region, estadisticas_region, rutas_ejemplos_visuales)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        examples_save_dir = None
        if save_examples:
            if examples_dir is None:
                examples_save_dir = os.path.join(output_dir, "extraction_examples")
            else:
                examples_save_dir = examples_dir
            os.makedirs(examples_save_dir, exist_ok=True)
        
        region_paths = []
        example_paths = []
        
        total_pixels = 0
        region_pixels = 0
        bbox_sizes = []
        examples_saved = 0
        skipped_no_region = 0
        processed_count = 0
        
        print(f"    Extrayendo región de interés de {len(image_paths)} imágenes ({method_name})...")
        
        for idx, (img_path, mask_path) in enumerate(zip(image_paths, mask_paths)):
            # Cargar imagen y máscara
            image = np.array(Image.open(img_path).convert("L"))
            mask = self.region_extractor.load_mask(mask_path)
            
            # Redimensionar imagen al tamaño de la máscara
            if image.shape != mask.shape:
                image_pil = Image.fromarray(image.astype(np.uint8))
                image_pil = image_pil.resize((mask.shape[1], mask.shape[0]), Image.LANCZOS)
                image = np.array(image_pil)
            
            # Estadísticas
            total_pixels += mask.size
            region_pixels_count = np.sum(mask)
            region_pixels += region_pixels_count
            
            # Verificar si hay región de infarto
            if region_pixels_count == 0:
                skipped_no_region += 1
                if self.verbose:
                    print(f" Saltando {os.path.basename(img_path)}: sin región de infarto")
                continue
            
            # Decidir si guardar ejemplo
            should_save_example = (save_examples and 
                                  examples_saved < num_examples and 
                                  processed_count % max(1, (len(image_paths) - skipped_no_region) // (num_examples + 1)) == 0)
            
            if crop_to_bbox:
                try:
                    cropped_image, cropped_mask = self.region_extractor.crop_to_region(image, mask)
                    region_image = self.region_extractor.extract_region(cropped_image, cropped_mask)
                    bbox_sizes.append(region_image.shape)
                    
                    # Guardar ejemplo visual si corresponde
                    if should_save_example:
                        example_name = f"example_{examples_saved+1:02d}_{os.path.splitext(os.path.basename(img_path))[0]}"
                        example_path = self.region_extractor.save_extraction_example(
                            image, mask, 
                            self.region_extractor.extract_region(image, mask),
                            examples_save_dir, example_name
                        )
                        example_paths.append(example_path)
                        examples_saved += 1
                        
                except ValueError as e:
                    print(f"      ⚠️  Advertencia en {os.path.basename(img_path)}: {e}")
                    print(f"          Usando imagen completa")
                    region_image = self.region_extractor.extract_region(image, mask)
                    
                    if should_save_example:
                        example_name = f"example_{examples_saved+1:02d}_{os.path.splitext(os.path.basename(img_path))[0]}"
                        example_path = self.region_extractor.save_extraction_example(
                            image, mask, region_image, examples_save_dir, example_name
                        )
                        example_paths.append(example_path)
                        examples_saved += 1
            else:
                region_image = self.region_extractor.extract_region(image, mask)
                
                if should_save_example:
                    example_name = f"example_{examples_saved+1:02d}_{os.path.splitext(os.path.basename(img_path))[0]}"
                    example_path = self.region_extractor.save_extraction_example(
                        image, mask, region_image, examples_save_dir, example_name
                    )
                    example_paths.append(example_path)
                    examples_saved += 1
            
            # Guardar imagen de región
            out_path = os.path.join(output_dir, os.path.basename(img_path))
            Image.fromarray(region_image.astype(np.uint8)).save(out_path)
            region_paths.append(out_path)
            
            processed_count += 1
        
        # Calcular estadísticas
        stats = {
            "total_images": len(image_paths),
            "processed_images": len(region_paths),
            "skipped_no_region": skipped_no_region,
            "total_pixels": total_pixels,
            "region_pixels": region_pixels,
            "region_percentage": (region_pixels / total_pixels * 100) if total_pixels > 0 else 0,
            "avg_bbox_size": tuple(np.mean(bbox_sizes, axis=0).astype(int)) if bbox_sizes else None,
            "examples_saved": examples_saved
        }
        
        print(f"    ✓ Región extraída: {stats['region_percentage']:.2f}% de píxeles totales")
        print(f"    ✓ Imágenes procesadas: {stats['processed_images']}/{stats['total_images']}")
        if skipped_no_region > 0:
            print(f"    Imágenes sin infarto saltadas: {skipped_no_region}")
        if stats['avg_bbox_size']:
            print(f"    ✓ Tamaño promedio de bounding box: {stats['avg_bbox_size']}")
        if save_examples:
            print(f"    ✓ Guardados {examples_saved} ejemplos visuales en: {examples_save_dir}")
        
        return region_paths, stats, example_paths
    
    def create_comparison_grid(self, real_examples: List[str], segdiff_examples: List[str], 
                               spade_examples: List[str], save_dir: str):
        """
        Crea grids de comparación mostrando Real, SegDiff y SPADE lado a lado.
        
        Parameters
        ----------
        real_examples : List[str]
            Rutas a las imágenes de ejemplo de Real
        segdiff_examples : List[str]
            Rutas a las imágenes de ejemplo de SegDiff
        spade_examples : List[str]
            Rutas a las imágenes de ejemplo de SPADE
        save_dir : str
            Directorio donde guardar las comparaciones
        """
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"\n    Creando visualizaciones comparativas...")
        
        num_comparisons = min(len(real_examples), len(segdiff_examples), len(spade_examples))
        
        for i in range(num_comparisons):
            # Cargar las imágenes
            real_img = Image.open(real_examples[i])
            segdiff_img = Image.open(segdiff_examples[i])
            spade_img = Image.open(spade_examples[i])
            
            # Crear figura con 3 filas y más espacio para títulos
            fig = plt.figure(figsize=(12, 15))
            gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.25, top=0.94, bottom=0.02)
            
            # Real
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.imshow(real_img)
            ax1.set_title('REAL IMAGE', fontsize=12, fontweight='bold', pad=15,
                         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.3))
            ax1.axis('off')
            
            # SegDiff
            ax2 = fig.add_subplot(gs[1, 0])
            ax2.imshow(segdiff_img)
            ax2.set_title('SEGDIFF (Generated)', fontsize=12, fontweight='bold', pad=15,
                         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.3))
            ax2.axis('off')
            
            # SPADE
            ax3 = fig.add_subplot(gs[2, 0])
            ax3.imshow(spade_img)
            ax3.set_title('SPADE (Generated)', fontsize=12, fontweight='bold', pad=15,
                         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.3))
            ax3.axis('off')
            
            # Título general
            example_name = os.path.splitext(os.path.basename(real_examples[i]))[0].replace('_extraction', '')

            
            # Guardar
            output_path = os.path.join(save_dir, f"comparison_{i+1:02d}_{example_name}.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', pad_inches=0.3)
            plt.close()
        
        print(f"    ✓ Creadas {num_comparisons} visualizaciones comparativas")
        print(f"    ✓ Guardadas en: {save_dir}")
    
    def _match_triplets(self, real_files: list, synth_files: list, mask_files: list,
                       method_name: str = "sintético") -> Tuple[list, list, list]:
        """Empareja imágenes reales, sintéticas y máscaras por nombre."""
        real_names = {os.path.splitext(os.path.basename(f))[0]: f for f in real_files}
        synth_names = {os.path.splitext(os.path.basename(f))[0]: f for f in synth_files}
        mask_names = {os.path.splitext(os.path.basename(f))[0]: f for f in mask_files}
        
        common_names = set(real_names.keys()) & set(synth_names.keys()) & set(mask_names.keys())
        
        if len(common_names) == 0:
            raise ValueError(
                f"No se encontraron nombres coincidentes entre real, {method_name} y máscaras.\n"
                f"Asegúrate de que las imágenes y máscaras tienen nombres correspondientes."
            )
        
        print(f"\n  ℹ️  Encontrados {len(common_names)} archivos con nombres coincidentes")
        print(f"      (real + {method_name} + máscara)")
        
        matched_real = [real_names[name] for name in sorted(common_names)]
        matched_synth = [synth_names[name] for name in sorted(common_names)]
        matched_masks = [mask_names[name] for name in sorted(common_names)]
        
        return matched_real, matched_synth, matched_masks
    
    def initialize_extractor(self):
        """Inicializa el extractor de características RadDino."""
        print("\n[1/8] Inicializando extractor RadDino...")
        print("  • Cargando modelo microsoft/rad-dino (especializado en imágenes médicas)...")
        
        try:
            self.extractor = features_extraction.RadDinoFeatureExtractor()
            print("  ✓ Extractor inicializado correctamente")
        except Exception as e:
            print(f"  ✗ Error al inicializar extractor: {e}")
            raise
    
    def extract_features(self, image_folder: str, dataset_name: str = "") -> pd.DataFrame:
        """Extrae características de todas las imágenes en una carpeta."""
        if not os.path.exists(image_folder):
            raise FileNotFoundError(f"La carpeta no existe: {image_folder}")
        
        image_files = self._filter_image_files(image_folder)
        
        if len(image_files) == 0:
            raise ValueError(f"No se encontraron imágenes válidas en: {image_folder}")
        
        print(f"\n  Procesando {dataset_name}:")
        print(f"  • Total de imágenes: {len(image_files)}")
        print(f"  • Extrayendo características...")
        
        start_time = time.time()
        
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
        real_region_paths: List[str],
        synth_region_paths: List[str],
        method_name: str,
        real_folder:str,
        synth_folder:str
    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """Calcula TODAS las métricas para un método específico en la región de interés."""
        print(f"\n  Evaluando {method_name} (solo región):")
        print("  " + "-"*76)
        
        results = OrderedDict()
        computation_times = {}
        
        # 1. Frechet Distance
        print("    [1/7] Frechet Distance (FD)...", end=" ")
        start = time.time()
        try:
            fd = metrics.FrechetDistance()
            fd_value = fd.calculate(real_features, synth_features)
            results["FD"] = float(fd_value)
            computation_times["FD"] = time.time() - start
            print(f"✓ {results['FD']:.6f} ({computation_times['FD']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["FD"] = None
            computation_times["FD"] = 0

        
        # 2. Frechet Radiomic Distance (FRD)
        print("    [2/7] Frechet Radiomic Distance (FRD)...", end=" ")
        start = time.time()
        if real_folder and synth_folder:
            frd_folders_value, frd_folders_time = self.calculate_frd_from_folders(real_folder, synth_folder)
            results["FRD"] = frd_folders_value
            computation_times["FRD"] = frd_folders_time
        else:
            results["FRD"] = None
            computation_times["FRD"] = 0
        


        # 3. Kernel Distance
        print("    [3/7] Kernel Distance (KID)...", end=" ")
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
        
        # 4. LPIPS
        print("    [4/7] LPIPS...", end=" ")
        start = time.time()
        try:
            MIN_SIZE = 32
            real_lpips = []
            synth_lpips = []

            for r, s in zip(real_region_paths, synth_region_paths):
                w, h = Image.open(r).size
                if w >= MIN_SIZE and h >= MIN_SIZE:
                    real_lpips.append(r)
                    synth_lpips.append(s)
            
            print(f"({len(real_lpips)}/{len(real_region_paths)} regiones válidas)", end=" ")

            lpips_metric = metrics.LPIPSMetric(net="alex", device=self.device)
            lpips_value = lpips_metric.calculate_from_paths(real_lpips, synth_lpips)

            results["LPIPS"] = float(lpips_value)
            computation_times["LPIPS"] = time.time() - start
            print(f"✓ {results['LPIPS']:.6f} ({computation_times['LPIPS']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["LPIPS"] = None
            computation_times["LPIPS"] = 0
        
        # 5. MS-SSIM
        print("    [5/7] MS-SSIM...", end=" ")
        start = time.time()
        try:
            msssim = metrics.MSSSIMMetric(data_range=1.0)
            msssim_value = msssim.calculate_from_paths(real_region_paths, synth_region_paths)
            results["MS-SSIM"] = float(msssim_value)
            computation_times["MS-SSIM"] = time.time() - start
            print(f"✓ {results['MS-SSIM']:.6f} ({computation_times['MS-SSIM']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["MS-SSIM"] = None
            computation_times["MS-SSIM"] = 0
        
        # 5. SSIM
        print("    [6/7] SSIM...", end=" ")
        start = time.time()
        try:
            ssim = metrics.SSIMMetric(data_range=1.0)
            ssim_value = ssim.calculate_from_paths(real_region_paths, synth_region_paths)
            results["SSIM"] = float(ssim_value)
            computation_times["SSIM"] = time.time() - start
            print(f"✓ {results['SSIM']:.6f} ({computation_times['SSIM']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["SSIM"] = None
            computation_times["SSIM"] = 0
        
        # 6. PSNR
        print("    [7/7] PSNR...", end=" ")
        start = time.time()
        try:
            psnr = metrics.PSNRMetric(max_val=1.0)
            psnr_value = psnr.calculate_from_paths(real_region_paths, synth_region_paths)
            results["PSNR"] = float(psnr_value)
            computation_times["PSNR"] = time.time() - start
            print(f"✓ {results['PSNR']:.6f} ({computation_times['PSNR']:.2f}s)")
        except Exception as e:
            print(f"✗ Error: {e}")
            results["PSNR"] = None
            computation_times["PSNR"] = 0
        
        total_time = sum(computation_times.values())
        print(f"  ✓ Total para {method_name}: {total_time:.2f}s")
        
        return results, computation_times
    
    def compare_methods(self, segdiff_results: Dict[str, Any], 
                       spade_results: Dict[str, Any]) -> Dict[str, str]:
        """Compara los resultados de ambos métodos y determina el ganador por métrica."""
        comparison = OrderedDict()
        
        lower_is_better = ["FD", "FRD", "KID", "LPIPS"]
        higher_is_better = ["MS-SSIM", "SSIM", "PSNR"]
        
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
                               region_stats_segdiff: Dict[str, Any],
                               region_stats_spade: Dict[str, Any]):
        """Imprime una tabla comparativa de resultados."""
        print("\n" + "="*80)
        print("TABLA COMPARATIVA DE RESULTADOS (REGIÓN ESPECÍFICA)")
        print("="*80)
        print(f"\nImágenes evaluadas: {region_stats_segdiff['total_images']}")
        print(f"Región evaluada: {region_stats_segdiff['region_percentage']:.2f}% de píxeles")
        print(f"Color de región: RGB{tuple(self.region_extractor.region_color)}")
        print(f"Extractor: RadDino (microsoft/rad-dino)")
        
        print("\n" + "-"*80)
        print(f"{'Métrica':<15} {'SegDiff':>15} {'SPADE':>15} {'Mejor':>15} {'Criterio':>15}")
        print("-"*80)
        
        criteria = {
            "FD": "↓ Menor",
            "FRD": "↓ Menor",
            "KID": "↓ Menor", 
            "LPIPS": "↓ Menor",
            "MS-SSIM": "↑ Mayor",
            "SSIM": "↑ Mayor",
            "PSNR": "↑ Mayor"
        }
        
        for metric_name in segdiff_results.keys():
            seg_val = segdiff_results[metric_name]
            spa_val = spade_results[metric_name]
            winner = comparison[metric_name]
            criterion = criteria.get(metric_name, "")
            
            seg_str = f"{seg_val:.6f}" if seg_val is not None else "ERROR"
            spa_str = f"{spa_val:.6f}" if spa_val is not None else "ERROR"
            
            if winner == "SegDiff":
                seg_str = f"{seg_str} *"
            elif winner == "SPADE":
                spa_str = f"{spa_str} *"
            
            print(f"{metric_name:<15} {seg_str:>15} {spa_str:>15} {winner:>15} {criterion:>15}")
        
        print("-"*80)
        
        segdiff_wins = sum(1 for v in comparison.values() if v == "SegDiff")
        spade_wins = sum(1 for v in comparison.values() if v == "SPADE")
        ties = sum(1 for v in comparison.values() if v == "Empate")
        
        print(f"\nRESUMEN:")
        print(f"  SegDiff gana en: {segdiff_wins} métricas")
        print(f"  SPADE gana en: {spade_wins} métricas")
        print(f"  Empates: {ties}")
        
        if segdiff_wins > spade_wins:
            print(f"\n  🏆 GANADOR GENERAL (en región): SegDiff")
        elif spade_wins > segdiff_wins:
            print(f"\n  🏆 GANADOR GENERAL (en región): SPADE")
        else:
            print(f"\n  🤝 EMPATE GENERAL (en región)")
        
        print("\n" + "="*80)
    
    def save_comparison_results(self, segdiff_results: Dict[str, Any],
                                spade_results: Dict[str, Any],
                                comparison: Dict[str, str],
                                segdiff_times: Dict[str, float],
                                spade_times: Dict[str, float],
                                output_path: str,
                                metadata: Dict[str, Any]):
        """Guarda los resultados de la comparación en archivos CSV y JSON."""
        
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
        
        csv_path = output_path.replace('.csv', '') + '_region_comparison.csv'
        comparison_df.to_csv(csv_path, index=False)
        print(f"\n✓ Tabla comparativa guardada en: {csv_path}")
        
        json_path = output_path.replace('.csv', '_region_comparison.json')
        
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
            json.dump(
                full_results,
                f,
                indent=2,
                default=lambda o: o.item() if hasattr(o, "item") else o)
        print(f"✓ Resultados completos guardados en: {json_path}")


def parse_color(color_str: str) -> Tuple[int, int, int]:
    """Parsea un string de color RGB."""
    try:
        r, g, b = map(int, color_str.split(','))
        if not all(0 <= v <= 255 for v in [r, g, b]):
            raise ValueError("Los valores RGB deben estar entre 0 y 255")
        return (r, g, b)
    except Exception as e:
        raise ValueError(f"Formato de color inválido. Use 'R,G,B' (ej: '179,38,38'): {e}")


def main():
    """Función principal del script."""
    parser = argparse.ArgumentParser(
        description="Comparar SegDiff vs SPADE en región específica de imágenes CT con visualización mejorada",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("--real_path", type=str, required=True, help="Ruta a la carpeta con imágenes CT reales")
    parser.add_argument("--segdiff_path", type=str, required=True, help="Ruta a la carpeta con imágenes CT generadas por SegDiff")
    parser.add_argument("--spade_path", type=str, required=True, help="Ruta a la carpeta con imágenes CT generadas por SPADE")
    parser.add_argument("--mask_path", type=str, required=True, help="Ruta a la carpeta con máscaras RGB")
    parser.add_argument("--region_color", type=str, default="179,38,38", help="Color RGB de la región de interés (default: '179,38,38')")
    parser.add_argument("--color_tolerance", type=int, default=5, help="Tolerancia en valores RGB (default: 5)")
    parser.add_argument("--batch_size", type=int, default=8, help="Tamaño del batch (default: 8)")
    parser.add_argument("--output_dir", type=str, default="./region_comparison_results", help="Directorio para resultados")
    parser.add_argument("--examples_dir", type=str, default=None, help="Ruta personalizada para ejemplos visuales")
    parser.add_argument("--num_examples", type=int, default=5, help="Número de ejemplos visuales (default: 5)")
    parser.add_argument("--quiet", action="store_true", help="Modo silencioso")
    
    args = parser.parse_args()
    
    # Parsear color
    try:
        region_color = parse_color(args.region_color)
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    
    # Validar rutas
    for path_name, path_value in [("real", args.real_path), ("SegDiff", args.segdiff_path), 
                                   ("SPADE", args.spade_path), ("máscaras", args.mask_path)]:
        if not os.path.exists(path_value):
            print(f"❌ Error: La ruta de {path_name} no existe: {path_value}")
            sys.exit(1)
    
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Inicializar evaluador
    evaluator = CTRegionComparisonEvaluator(
        region_color=region_color,
        batch_size=args.batch_size,
        verbose=not args.quiet
    )
    evaluator.region_extractor.tolerance = args.color_tolerance
    
    # Inicializar extractor
    evaluator.initialize_extractor()
    
    # Obtener y emparejar archivos
    print("\n[2/8] Verificando y emparejando imágenes con máscaras...")
    print("="*80)
    
    try:
        real_files = evaluator._filter_image_files(args.real_path)
        segdiff_files = evaluator._filter_image_files(args.segdiff_path)
        spade_files = evaluator._filter_image_files(args.spade_path)
        mask_files = evaluator._filter_image_files(args.mask_path)
        
        for name, files, path in [("reales", real_files, args.real_path),
                                  ("SegDiff", segdiff_files, args.segdiff_path),
                                  ("SPADE", spade_files, args.spade_path),
                                  ("máscaras", mask_files, args.mask_path)]:
            if len(files) == 0:
                raise ValueError(f"No se encontraron imágenes en: {path}")
        
        print(f"\nArchivos encontrados:")
        print(f"  • Reales: {len(real_files)}")
        print(f"  • SegDiff: {len(segdiff_files)}")
        print(f"  • SPADE: {len(spade_files)}")
        print(f"  • Máscaras: {len(mask_files)}")
        
        real_segdiff, segdiff_matched, masks_segdiff = evaluator._match_triplets(
            real_files, segdiff_files, mask_files, "SegDiff"
        )
        real_spade, spade_matched, masks_spade = evaluator._match_triplets(
            real_files, spade_files, mask_files, "SPADE"
        )
        
        min_triplets = min(len(real_segdiff), len(real_spade))
        
        if len(real_segdiff) != len(real_spade):
            print(f"\n  ⚠️  Diferentes números de triplets válidos:")
            print(f"      SegDiff: {len(real_segdiff)}, SPADE: {len(real_spade)}")
            print(f"      Usando {min_triplets} triplets para comparación justa")
            real_segdiff = real_segdiff[:min_triplets]
            segdiff_matched = segdiff_matched[:min_triplets]
            masks_segdiff = masks_segdiff[:min_triplets]
            real_spade = real_spade[:min_triplets]
            spade_matched = spade_matched[:min_triplets]
            masks_spade = masks_spade[:min_triplets]
        
        print(f"\n  ✓ Total de triplets válidos para comparación: {min_triplets}")
        
    except Exception as e:
        print(f"\n❌ Error durante el emparejamiento: {e}")
        sys.exit(1)
    
    # Crear directorios de ejemplos
    print("\n[3/8] Extrayendo regiones de interés...")
    print("="*80)
    
    import tempfile
    import shutil
    
    if args.examples_dir:
        examples_base = args.examples_dir
    else:
        examples_base = os.path.join(args.output_dir, "visual_examples")
    
    examples_real_dir = os.path.join(examples_base, "1_real")
    examples_segdiff_dir = os.path.join(examples_base, "2_segdiff")
    examples_spade_dir = os.path.join(examples_base, "3_spade")
    comparisons_dir = os.path.join(examples_base, "4_comparisons")
    
    for dir_path in [examples_real_dir, examples_segdiff_dir, examples_spade_dir, comparisons_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    num_examples_light = min(5, args.num_examples)
    
    try:
        temp_dir = tempfile.mkdtemp()
        
        temp_real_segdiff_region = os.path.join(temp_dir, "real_segdiff_region")
        temp_segdiff_region = os.path.join(temp_dir, "segdiff_region")
        temp_real_spade_region = os.path.join(temp_dir, "real_spade_region")
        temp_spade_region = os.path.join(temp_dir, "spade_region")
        
        print("\n  Real images:")
        real_segdiff_region_paths, stats_real_segdiff, real_examples = evaluator._extract_and_save_region(
            real_segdiff, masks_segdiff, temp_real_segdiff_region, 
            crop_to_bbox=True, save_examples=True, num_examples=num_examples_light,
            examples_dir=examples_real_dir, method_name="Real"
        )
        
        print("\n  SegDiff images:")
        segdiff_region_paths, stats_segdiff, segdiff_examples = evaluator._extract_and_save_region(
            segdiff_matched, masks_segdiff, temp_segdiff_region, 
            crop_to_bbox=True, save_examples=True, num_examples=num_examples_light,
            examples_dir=examples_segdiff_dir, method_name="SegDiff"
        )
        
        print("\n  SPADE images:")
        real_spade_region_paths, stats_real_spade, _ = evaluator._extract_and_save_region(
            real_spade, masks_spade, temp_real_spade_region, 
            crop_to_bbox=True, save_examples=False, method_name="Real (SPADE)"
        )
        spade_region_paths, stats_spade, spade_examples = evaluator._extract_and_save_region(
            spade_matched, masks_spade, temp_spade_region, 
            crop_to_bbox=True, save_examples=True, num_examples=num_examples_light,
            examples_dir=examples_spade_dir, method_name="SPADE"
        )
        
        print("\n  ✓ Extracción de regiones completada")
        
    except Exception as e:
        print(f"\n❌ Error durante la extracción de regiones: {e}")
        if 'temp_dir' in locals():
            shutil.rmtree(temp_dir, ignore_errors=True)
        sys.exit(1)
    
    # Crear visualizaciones comparativas
    print("\n[4/8] Creando visualizaciones comparativas...")
    print("="*80)
    
    try:
        evaluator.create_comparison_grid(real_examples, segdiff_examples, spade_examples, comparisons_dir)
        
        print(f"\n  📁 Ejemplos visuales guardados en:")
        print(f"      {examples_base}/")
        print(f"      ├── 1_real/          ({len(real_examples)} ejemplos)")
        print(f"      ├── 2_segdiff/       ({len(segdiff_examples)} ejemplos)")
        print(f"      ├── 3_spade/         ({len(spade_examples)} ejemplos)")
        print(f"      └── 4_comparisons/   ({min(len(real_examples), len(segdiff_examples), len(spade_examples))} grids comparativos)")
        
    except Exception as e:
        print(f"\n❌ Error creando visualizaciones: {e}")
        import traceback
        traceback.print_exc()
    
    # Extraer características
    print("\n[5/8] Extrayendo características de regiones...")
    print("="*80)
    
    try:
        real_segdiff_features = evaluator.extract_features(
            temp_real_segdiff_region, "Regiones REALES (para SegDiff)"
        )
        segdiff_features = evaluator.extract_features(
            temp_segdiff_region, "Regiones SEGDIFF"
        )
        real_spade_features = evaluator.extract_features(
            temp_real_spade_region, "Regiones REALES (para SPADE)"
        )
        spade_features = evaluator.extract_features(
            temp_spade_region, "Regiones SPADE"
        )
        
    except Exception as e:
        print(f"\n❌ Error durante la extracción de características: {e}")
        shutil.rmtree(temp_dir, ignore_errors=True)
        sys.exit(1)
    
    # Calcular métricas
    print("\n[6/8] Calculando todas las métricas...")
    print("="*80)
    
    try:
        segdiff_results, segdiff_times = evaluator.calculate_all_metrics(
            real_segdiff_features, segdiff_features,
            real_segdiff_region_paths, segdiff_region_paths,
            "SegDiff", temp_real_segdiff_region, temp_segdiff_region
        )
        
        spade_results, spade_times = evaluator.calculate_all_metrics(
            real_spade_features, spade_features,
            real_spade_region_paths, spade_region_paths,
            "SPADE", temp_real_spade_region, temp_spade_region
        )
        
    except Exception as e:
        print(f"\n❌ Error calculando métricas: {e}")
        import traceback
        traceback.print_exc()
        shutil.rmtree(temp_dir, ignore_errors=True)
        sys.exit(1)
    
    shutil.rmtree(temp_dir)
    
    # Comparar resultados
    print("\n[7/8] Comparando resultados...")
    comparison = evaluator.compare_methods(segdiff_results, spade_results)
    
    evaluator.print_comparison_table(
        segdiff_results, spade_results, comparison,
        stats_segdiff, stats_spade
    )
    
    # Guardar resultados
    print("\n[8/8] Guardando resultados...")
    
    metadata = {
        "timestamp": timestamp,
        "real_images_path": args.real_path,
        "segdiff_images_path": args.segdiff_path,
        "spade_images_path": args.spade_path,
        "mask_path": args.mask_path,
        "region_color_rgb": region_color,
        "color_tolerance": args.color_tolerance,
        "num_images_total": min_triplets,
        "num_images_processed_segdiff": stats_segdiff['processed_images'],
        "num_images_processed_spade": stats_spade['processed_images'],
        "num_images_skipped_no_region_segdiff": stats_segdiff['skipped_no_region'],
        "num_images_skipped_no_region_spade": stats_spade['skipped_no_region'],
        "region_percentage_segdiff": stats_segdiff['region_percentage'],
        "region_percentage_spade": stats_spade['region_percentage'],
        "avg_bbox_size_segdiff": stats_segdiff.get('avg_bbox_size'),
        "avg_bbox_size_spade": stats_spade.get('avg_bbox_size'),
        "feature_dimension": real_segdiff_features.shape[1],
        "extractor": "RadDino (microsoft/rad-dino)",
        "batch_size": args.batch_size,
        "device": evaluator.device,
        "evaluation_mode": "region_specific",
        "visual_examples_saved": len(real_examples)
    }
    
    output_path = os.path.join(args.output_dir, f"segdiff_vs_spade_{timestamp}.csv")
    
    evaluator.save_comparison_results(
        segdiff_results, spade_results, comparison,
        segdiff_times, spade_times,
        output_path, metadata
    )
    
    print("\n" + "="*80)
    print("✓ COMPARACIÓN DE REGIÓN COMPLETADA EXITOSAMENTE")
    print("="*80)
    print(f"\nResultados guardados en: {args.output_dir}")
    print(f"  • CSV: segdiff_vs_spade_{timestamp}_region_comparison.csv")
    print(f"  • JSON: segdiff_vs_spade_{timestamp}_region_comparison.json")
    print(f"\nVisualizaciones guardadas en: {examples_base}")
    print(f"Región evaluada: {stats_segdiff['region_percentage']:.2f}% de píxeles")
    print(f"Color de región: RGB{region_color}")
    print()


if __name__ == "__main__":
    main()
