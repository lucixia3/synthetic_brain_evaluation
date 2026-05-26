import os
import cv2
import numpy as np
from pathlib import Path

def normalize_images(input_folder, output_folder):
    """
    Normaliza imágenes al rango [0,1] y las guarda en otra carpeta.
    
    Args:
        input_folder (str): Ruta de la carpeta con las imágenes originales
        output_folder (str): Ruta de la carpeta donde se guardarán las imágenes normalizadas
    """
    
    # Crear la carpeta de salida si no existe
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Extensiones de imagen soportadas
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    # Obtener lista de archivos de imagen
    image_files = [f for f in os.listdir(input_folder) 
                   if os.path.splitext(f)[1].lower() in extensions]
    
    if not image_files:
        print(f"No se encontraron imágenes en {input_folder}")
        return
    
    print(f"Procesando {len(image_files)} imágenes...")
    
    for idx, filename in enumerate(image_files, 1):
        try:
            # Leer la imagen
            input_path = os.path.join(input_folder, filename)
            image = cv2.imread(input_path)
            
            if image is None:
                print(f"[{idx}/{len(image_files)}] Error al leer: {filename}")
                continue
            
            # Normalizar al rango [0,1]
            normalized_image = image.astype(np.float32) / 255.0
            
            # Guardar la imagen normalizada
            output_path = os.path.join(output_folder, filename)
            
            # Convertir de vuelta a uint8 multiplicando por 255 para guardar
            # (si quieres guardar en float32, usa np.save en lugar de cv2.imwrite)
            output_image = (normalized_image * 255).astype(np.uint8)
            cv2.imwrite(output_path, output_image)
            
            print(f"[{idx}/{len(image_files)}] Normalizado: {filename}")
            
        except Exception as e:
            print(f"[{idx}/{len(image_files)}] Error procesando {filename}: {e}")
    
    print(f"\n✓ Proceso completado. Imágenes guardadas en: {output_folder}")


def normalize_images_float32(input_folder, output_folder):
    """
    Normaliza imágenes al rango [0,1] y las guarda como archivos .npy (float32).
    Útil si quieres mantener la precisión en [0,1].
    
    Args:
        input_folder (str): Ruta de la carpeta con las imágenes originales
        output_folder (str): Ruta de la carpeta donde se guardarán las imágenes normalizadas
    """
    
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = [f for f in os.listdir(input_folder) 
                   if os.path.splitext(f)[1].lower() in extensions]
    
    if not image_files:
        print(f"No se encontraron imágenes en {input_folder}")
        return
    
    print(f"Procesando {len(image_files)} imágenes (guardando como .npy)...")
    
    for idx, filename in enumerate(image_files, 1):
        try:
            input_path = os.path.join(input_folder, filename)
            image = cv2.imread(input_path)
            
            if image is None:
                print(f"[{idx}/{len(image_files)}] Error al leer: {filename}")
                continue
            
            # Normalizar al rango [0,1]
            normalized_image = image.astype(np.float32) / 255.0
            
            # Guardar como archivo .npy
            name_without_ext = os.path.splitext(filename)[0]
            output_path = os.path.join(output_folder, f"{name_without_ext}.npy")
            np.save(output_path, normalized_image)
            
            print(f"[{idx}/{len(image_files)}] Normalizado: {filename}")
            
        except Exception as e:
            print(f"[{idx}/{len(image_files)}] Error procesando {filename}: {e}")
    
    print(f"\n✓ Proceso completado. Archivos .npy guardados en: {output_folder}")


if __name__ == "__main__":
    # Configuración
    INPUT_FOLDER = "/Users/janacasaupueyo/Desktop/dataset_complet/SPADE_dataset_only_infarct/test_val_total_images"  # Cambiar a tu carpeta
    OUTPUT_FOLDER = "/Users/janacasaupueyo/Desktop/dataset_complet/SPADE_dataset_only_infarct/test_val_total_images_normalized"  # Carpeta de salida
    
    # Opción 1: Guardar como imágenes normales (recomendado si necesitas visualizarlas)
    normalize_images(INPUT_FOLDER, OUTPUT_FOLDER)
    
    # Opción 2: Guardar como archivos .npy con valores en [0,1]
    # normalize_images_float32(INPUT_FOLDER, OUTPUT_FOLDER + "_float32")
