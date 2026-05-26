"""
Script completo para evaluar métricas de similitud entre imágenes CT reales y sintéticas.

Este script utiliza RadDino como extractor de características y calcula todas las métricas
disponibles en el paquete synthval.

Uso:
    python evaluate.py --real_path /ruta/imagenes/reales --synth_path /ruta/imagenes/sinteticas

Autor: Jana Casa Pueyo
Fecha: 2024
"""

import argparse
import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
import torch
from PIL import Image


# Importar módulos de synthval
try:
    import synthval.features_extraction as features_extraction
    import synthval.metrics as metrics
except ImportError as e:
    print(f"❌ Error: No se pudieron importar los módulos de synthval: {e}")
    print("Asegúrate de que el paquete 'synthval' está instalado y en el PYTHONPATH.")
    sys.exit(1)


class CTImageEvaluator:
    """Clase para evaluar imágenes CT reales vs sintéticas usando RadDino y todas las métricas disponibles."""
    
    def __init__(self, batch_size: int = 8, verbose: bool = True):
        """
        Inicializa el evaluador.
        
        Parameters
        ----------
        batch_size : int
            Tamaño del batch para procesamiento (default: 8 para optimizar memoria).
        verbose : bool
            Si True, muestra información detallada del proceso.
        """
        self.batch_size = batch_size
        self.verbose = verbose
        self.extractor = None
        self.device = self._detect_device()
        
        print("\n" + "="*80)
        print("EVALUADOR DE IMÁGENES CT: REAL vs SINTÉTICO")
        print("="*80)
        print(f"Dispositivo detectado: {self.device}")
        print(f"Batch size: {self.batch_size}")
        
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
            Lista de rutas de archivos de imagen válidos.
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
    
    def initialize_extractor(self):
        """Inicializa el extractor de características RadDino."""
        print("\n[1/4] Inicializando extractor RadDino...")
        print("  • Cargando modelo microsoft/rad-dino (especializado en imágenes médicas)...")
        
        try:
            self.extractor = features_extraction.RadDinoFeatureExtractor()
            print("  ✓ Extractor inicializado correctamente")
        except Exception as e:
            print(f"  ✗ Error al inicializar extractor: {e}")
            raise
    
    def extract_features(self, image_folder: str, dataset_name: str = "") -> pd.DataFrame:
        """
        Extrae características de todas las imágenes en una carpeta.
        
        Parameters
        ----------
        image_folder : str
            Ruta a la carpeta con imágenes.
        dataset_name : str
            Nombre descriptivo del dataset (para mensajes).
            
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
        print(f"  • Extrayendo características (esto puede tardar varios minutos)...")
        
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
        print(f"  ✓ Tiempo transcurrido: {elapsed_time:.2f}s")
        
        # Liberar memoria GPU si está disponible
        if self.device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return features_df
    
    def calculate_all_metrics(self, real_features: pd.DataFrame, 
                             synth_features: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """
        Calcula todas las métricas de similitud disponibles.
        
        Parameters
        ----------
        real_features : pd.DataFrame
            Características de imágenes reales.
        synth_features : pd.DataFrame
            Características de imágenes sintéticas.
            
        Returns
        -------
        Tuple[Dict[str, Any], Dict[str, float]]
            Tupla con (resultados, tiempos de cómputo).
        """
        print("\n[3/4] Calculando métricas de similitud...")
        print("="*80)
        
        results = {}
        computation_times = {}
        
        # 1. Frechet Distance (FD)
        print("\n  [1/7] Calculando Frechet Distance...")
        start = time.time()
        try:
            fd = metrics.FrechetDistance()
            fd_value = fd.calculate(real_features, synth_features)
            results["Frechet Distance"] = float(fd_value)
            computation_times["Frechet Distance"] = time.time() - start
            print(f"    ✓ FD = {results['Frechet Distance']:.6f} ({computation_times['Frechet Distance']:.2f}s)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results["Frechet Distance"] = None
            computation_times["Frechet Distance"] = 0
        
        # 2. Kernel Distance (KID)
        print("\n  [2/7] Calculando Kernel Distance...")
        start = time.time()
        try:
            kid = metrics.KernelDistance(max_subset_size=500, num_subsets=50)
            kid_value = kid.calculate(real_features, synth_features)
            results["Kernel Distance"] = float(kid_value)
            computation_times["Kernel Distance"] = time.time() - start
            print(f"    ✓ KID = {results['Kernel Distance']:.6f} ({computation_times['Kernel Distance']:.2f}s)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results["Kernel Distance"] = None
            computation_times["Kernel Distance"] = 0
        
        # 3. Precision & Recall Scores
        print("\n  [3/7] Calculando Precision & Recall...")
        start = time.time()
        try:
            pr = metrics.PRScores(num_nearest_n=3)
            pr_results = pr.calculate(real_features, synth_features)
            results["Precision"] = float(pr_results[0])
            results["Recall"] = float(pr_results[1])
            computation_times["Precision & Recall"] = time.time() - start
            print(f"    ✓ Precision = {results['Precision']:.6f}")
            print(f"    ✓ Recall = {results['Recall']:.6f}")
            print(f"    ✓ Tiempo: {computation_times['Precision & Recall']:.2f}s")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results["Precision"] = None
            results["Recall"] = None
            computation_times["Precision & Recall"] = 0
        
        # 4. Energy Distance
        print("\n  [4/7] Calculando Energy Distance...")
        start = time.time()
        try:
            ed = metrics.EnergyDistance()
            ed_value = ed.calculate(real_features, synth_features)
            results["Energy Distance"] = float(ed_value)
            computation_times["Energy Distance"] = time.time() - start
            print(f"    ✓ ED = {results['Energy Distance']:.6f} ({computation_times['Energy Distance']:.2f}s)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results["Energy Distance"] = None
            computation_times["Energy Distance"] = 0
        
        # 5. Wasserstein Distance
        print("\n  [5/7] Calculando Wasserstein Distance...")
        start = time.time()
        try:
            wd = metrics.WassersteinDistance()
            wd_value = wd.calculate(real_features, synth_features)
            results["Wasserstein Distance"] = float(wd_value)
            computation_times["Wasserstein Distance"] = time.time() - start
            print(f"    ✓ WD = {results['Wasserstein Distance']:.6f} ({computation_times['Wasserstein Distance']:.2f}s)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results["Wasserstein Distance"] = None
            computation_times["Wasserstein Distance"] = 0
        
        # 6. Mean Mahalanobis Distance
        print("\n  [6/7] Calculando Mean Mahalanobis Distance...")
        start = time.time()
        try:
            mmd = metrics.MeanMahalanobisDistance()
            mmd_value = mmd.calculate(real_features, synth_features)
            results["Mean Mahalanobis Distance"] = float(mmd_value)
            computation_times["Mean Mahalanobis Distance"] = time.time() - start
            print(f"    ✓ MMD = {results['Mean Mahalanobis Distance']:.6f} ({computation_times['Mean Mahalanobis Distance']:.2f}s)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results["Mean Mahalanobis Distance"] = None
            computation_times["Mean Mahalanobis Distance"] = 0
        
        # 7. KL Divergence
        print("\n  [7/7] Calculando KL Divergence...")
        start = time.time()
        try:
            kld = metrics.KLDivergenceEstimation(drop_duplicates=True)
            kld_value = kld.calculate(real_features, synth_features)
            results["KL Divergence"] = float(kld_value)
            computation_times["KL Divergence"] = time.time() - start
            print(f"    ✓ KLD = {results['KL Divergence']:.6f} ({computation_times['KL Divergence']:.2f}s)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results["KL Divergence"] = None
            computation_times["KL Divergence"] = 0
        
        print("\n" + "="*80)
        
        return results, computation_times
    
    def print_results_summary(self, results: Dict[str, Any], computation_times: Dict[str, float],
                             num_real: int, num_synth: int, feature_dim: int):
        """Imprime un resumen detallado de los resultados."""
        print("\n" + "="*80)
        print("RESUMEN DE RESULTADOS")
        print("="*80)
        print(f"\nExtractor: RadDino (microsoft/rad-dino)")
        print(f"Imágenes reales: {num_real}")
        print(f"Imágenes sintéticas: {num_synth}")
        print(f"Dimensión de características: {feature_dim}")
        print(f"\nMÉTRICAS DE SIMILITUD:")
        print("-" * 80)
        
        for metric_name, value in results.items():
            if value is not None:
                time_key = "Precision & Recall" if metric_name in ["Precision", "Recall"] else metric_name
                time_val = computation_times.get(time_key, 0)
                print(f"  {metric_name:.<45} {value:>12.6f}  ({time_val:.2f}s)")
            else:
                print(f"  {metric_name:.<45} {'ERROR':>12}")
        
        total_time = sum(computation_times.values())
        print("-" * 80)
        print(f"  {'TIEMPO TOTAL':.<45} {total_time:>12.2f}s")
        
        print("\n" + "="*80)
        print("INTERPRETACIÓN PARA IMÁGENES CT:")
        print("="*80)
        print("\n  Métricas de Distancia (MENOR es MEJOR):")
        print("  ----------------------------------------")
        print("  • Frechet Distance (FD):")
        print("      <50 = Excelente | 50-100 = Bueno | 100-200 = Aceptable | >200 = Pobre")
        print("  • KL Divergence, Wasserstein, Energy, Mahalanobis:")
        print("      Valores más bajos indican mayor similitud entre distribuciones")
        
        print("\n  Métricas de Calidad (MAYOR es MEJOR):")
        print("  --------------------------------------")
        print("  • Precision:")
        print("      >0.8 = Excelente | 0.6-0.8 = Bueno | <0.6 = Mejorable")
        print("      (Proporción de imágenes sintéticas que son realistas)")
        print("  • Recall:")
        print("      >0.8 = Excelente | 0.6-0.8 = Bueno | <0.6 = Mejorable")
        print("      (Diversidad de las imágenes sintéticas)")
        
        print("\n  Notas:")
        print("  • Precision alta + Recall alto = Imágenes sintéticas de alta calidad y diversas")
        print("  • Precision alto + Recall bajo = Imágenes realistas pero poco diversas")
        print("  • Precision bajo + Recall alto = Imágenes diversas pero poco realistas")
        print("="*80)
    
    def save_results(self, results: Dict[str, Any], computation_times: Dict[str, float],
                    output_path: str, metadata: Dict[str, Any]):
        """
        Guarda los resultados en archivo CSV y JSON.
        
        Parameters
        ----------
        results : Dict[str, Any]
            Diccionario con los resultados de las métricas.
        computation_times : Dict[str, float]
            Diccionario con los tiempos de cómputo.
        output_path : str
            Ruta base para guardar los archivos.
        metadata : Dict[str, Any]
            Metadatos adicionales del experimento.
        """
        # Crear DataFrame con resultados
        results_data = []
        for metric_name, value in results.items():
            time_key = "Precision & Recall" if metric_name in ["Precision", "Recall"] else metric_name
            time_val = computation_times.get(time_key, 0)
            
            results_data.append({
                "Metric": metric_name,
                "Value": value if value is not None else "ERROR",
                "Computation_Time_s": f"{time_val:.2f}"
            })
        
        results_df = pd.DataFrame(results_data)
        
        # Guardar CSV
        csv_path = output_path.replace('.csv', '') + '.csv'
        results_df.to_csv(csv_path, index=False)
        print(f"\n✓ Resultados guardados en: {csv_path}")
        
        # Guardar JSON con metadata completa
        json_path = output_path.replace('.csv', '.json')
        full_results = {
            "metadata": metadata,
            "metrics": {k: v for k, v in results.items()},
            "computation_times": computation_times,
            "total_time": sum(computation_times.values())
        }
        
        with open(json_path, 'w') as f:
            json.dump(full_results, f, indent=2)
        print(f"✓ Resultados detallados guardados en: {json_path}")


def main():
    """Función principal del script."""
    parser = argparse.ArgumentParser(
        description="Evaluar métricas de similitud entre imágenes CT reales y sintéticas usando RadDino",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python evaluate.py --real_path ./data/real --synth_path ./data/synthetic
  python evaluate.py --real_path ./real --synth_path ./synth --batch_size 16 --output_dir ./results
        """
    )
    
    parser.add_argument(
        "--real_path",
        type=str,
        required=True,
        help="Ruta a la carpeta con imágenes CT reales"
    )
    
    parser.add_argument(
        "--synth_path",
        type=str,
        required=True,
        help="Ruta a la carpeta con imágenes CT sintéticas"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Tamaño del batch para procesamiento (default: 8, usar valores más altos si tienes GPU potente)"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_results",
        help="Directorio para guardar resultados (default: ./evaluation_results)"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Modo silencioso (menos output durante la extracción de características)"
    )
    
    args = parser.parse_args()
    
    # Validar que las rutas existen
    if not os.path.exists(args.real_path):
        print(f"❌ Error: La ruta de imágenes reales no existe: {args.real_path}")
        sys.exit(1)
    
    if not os.path.exists(args.synth_path):
        print(f"❌ Error: La ruta de imágenes sintéticas no existe: {args.synth_path}")
        sys.exit(1)
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Timestamp para archivos
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Inicializar evaluador
    evaluator = CTImageEvaluator(
        batch_size=args.batch_size,
        verbose=not args.quiet
    )
    
    # Inicializar extractor
    evaluator.initialize_extractor()
    
    # Extraer características
    print("\n[2/4] Extrayendo características de las imágenes...")
    print("="*80)
    
    try:
        real_features = evaluator.extract_features(args.real_path, "imágenes REALES")
        synth_features = evaluator.extract_features(args.synth_path, "imágenes SINTÉTICAS")
    except Exception as e:
        print(f"\n❌ Error durante la extracción de características: {e}")
        sys.exit(1)
    
    # Verificar que ambos conjuntos tienen la misma dimensión
    if real_features.shape[1] != synth_features.shape[1]:
        print(f"\n❌ Error: Las dimensiones de características no coinciden!")
        print(f"   Real: {real_features.shape[1]}, Sintético: {synth_features.shape[1]}")
        sys.exit(1)
    
    # Calcular métricas
    try:
        results, computation_times = evaluator.calculate_all_metrics(real_features, synth_features)
    except Exception as e:
        print(f"\n❌ Error durante el cálculo de métricas: {e}")
        sys.exit(1)
    
    # Mostrar resultados
    evaluator.print_results_summary(
        results, 
        computation_times,
        num_real=real_features.shape[0],
        num_synth=synth_features.shape[0],
        feature_dim=real_features.shape[1]
    )
    
    # Guardar resultados
    print("\n[4/4] Guardando resultados...")
    
    metadata = {
        "timestamp": timestamp,
        "real_images_path": args.real_path,
        "synthetic_images_path": args.synth_path,
        "num_real_images": real_features.shape[0],
        "num_synthetic_images": synth_features.shape[0],
        "feature_dimension": real_features.shape[1],
        "extractor": "RadDino (microsoft/rad-dino)",
        "batch_size": args.batch_size,
        "device": evaluator.device
    }
    
    output_path = os.path.join(
        args.output_dir,
        f"evaluation_raddino_{timestamp}.csv"
    )
    
    evaluator.save_results(results, computation_times, output_path, metadata)
    
    print("\n" + "="*80)
    print("✓ EVALUACIÓN COMPLETADA EXITOSAMENTE")
    print("="*80)
    print(f"\nResultados guardados en: {args.output_dir}")
    print(f"  • CSV: evaluation_raddino_{timestamp}.csv")
    print(f"  • JSON: evaluation_raddino_{timestamp}.json")
    print()


if __name__ == "__main__":
    main()
