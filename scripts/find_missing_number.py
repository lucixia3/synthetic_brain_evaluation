import os
import shutil
from pathlib import Path

def get_numbers_from_folder(folder_path, pattern_prefix):
    """Extract 1-3 digit numbers from filenames (after last _ and before .png)"""
    numbers = set()
    for filename in os.listdir(folder_path):
        if filename.endswith('.png'):
            # Extract number between last '_' and '.png'
            parts = filename.split('_')
            if len(parts) >= 2:
                num_part = parts[-1].replace('.png', '')
                # Accept 1-3 digit numbers
                if num_part.isdigit() and 1 <= len(num_part) <= 3:
                    numbers.add(int(num_part))
    return numbers

def find_missing_numbers(folder1, folder2):
    """Compare numbers: find numbers in folder2 that are NOT in folder1"""
    numbers_folder1 = get_numbers_from_folder(folder1, 'img')
    numbers_folder2 = get_numbers_from_folder(folder2, 'img')
    
    missing = numbers_folder2 - numbers_folder1  # Invertido: números en folder2 que NO están en folder1
    return sorted(missing)

def find_and_copy_images_with_offset(search_folder, missing_numbers, output_folder, offset=147):
    """
    Find images by POSITION (not by filename number) and copy them with original missing number
    
    Parameters:
    - search_folder: Carpeta donde buscar las imágenes
    - missing_numbers: Lista de números faltantes
    - output_folder: Carpeta destino donde copiar las imágenes
    - offset: Valor a restar (por defecto 147)
    """
    # Crear carpeta destino si no existe
    os.makedirs(output_folder, exist_ok=True)
    
    # Obtener lista de todas las imágenes PNG ordenadas
    all_images = sorted([f for f in os.listdir(search_folder) if f.endswith('.png')])
    
    # Calcular índices a buscar (restar 147)
    indices_to_find = {num - offset: num for num in missing_numbers}  # {posición: número_original}
    
    copied_count = 0
    found_files = []
    not_found = []
    
    print(f"\n{'='*60}")
    print(f"🔢 Números faltantes: {missing_numbers}")
    print(f"➖ Restando {offset} a cada uno para obtener POSICIÓN...")
    print(f"🎯 Posiciones a buscar: {sorted(indices_to_find.keys())}")
    print(f"{'='*60}")
    print(f"\n📁 Carpeta: {search_folder}")
    print(f"📊 Total de imágenes: {len(all_images)}")
    print(f"💾 Guardando en: {output_folder}\n")
    
    for position, original_number in indices_to_find.items():
        # Verificar que la posición es válida
        if 0 <= position < len(all_images):
            source_filename = all_images[position]
            source_path = os.path.join(search_folder, source_filename)
            
            # Crear nuevo nombre con el número original
            new_filename = f"img_{original_number}.png"
            dest_path = os.path.join(output_folder, new_filename)
            
            try:
                shutil.copy2(source_path, dest_path)
                found_files.append((source_filename, position, new_filename))
                copied_count += 1
                # Mostrar renombre
                print(f"  ✓ Posición {position}: {source_filename} → {new_filename}")
            except Exception as e:
                print(f"  ✗ Error al copiar posición {position}: {e}")
        else:
            not_found.append(position)
            print(f"  ✗ Posición {position} no existe (total: {len(all_images)})")
    
    print(f"\n{'='*60}")
    print(f"✓ Proceso completado")
    print(f"  • Imágenes copiadas: {copied_count} / {len(indices_to_find)}")
    if not_found:
        print(f"  • Posiciones NO encontradas: {not_found}")
    print(f"  • Destino: {output_folder}")
    print(f"{'='*60}\n")
    
    return found_files

# Usage - CONFIGURACIÓN DE LAS 3 CARPETAS
# 1. Carpeta CON TODAS LAS IMÁGENES (donde se buscan las que faltan)
folder_all_images = '/Users/janacasaupueyo/Desktop/Segdiff_final/samples_many_nolesion'

# 2. Carpeta DE REFERENCIA (miras cuáles están aquí para saber cuáles faltan)
folder_reference = '/Users/janacasaupueyo/Desktop/synthetic_masks/no_lesion'

# 3. Carpeta ORIGEN (tercera carpeta: donde se seleccionan las imágenes con índice restado)
folder_third_source = '/Users/janacasaupueyo/Desktop/synthetic_masks_generation-main/generated/nolesion'  # Cambiar según necesites

# 4. Carpeta DESTINO (donde copias las imágenes que faltan)
output_folder = '/Users/janacasaupueyo/Desktop/missing_images_copy'

print("\n" + "="*60)
print("CONFIGURACIÓN DE CARPETAS")
print("="*60)
print(f"📦 Todas las imágenes: {folder_all_images}")
print(f"🔍 Referencia (comparar): {folder_reference}")
print(f"📂 Tercera carpeta (origen): {folder_third_source}")
print(f"💾 Guardar faltantes en: {output_folder}")
print("="*60)

# 1. Encontrar números faltantes
print("\n🔍 Analizando carpetas...")
numbers_all = get_numbers_from_folder(folder_all_images, 'img')
numbers_ref = get_numbers_from_folder(folder_reference, 'img')

print(f"  • Números en {folder_all_images.split('/')[-1]}: {len(numbers_all)} números")
print(f"    Primeros 10: {sorted(numbers_all)[:10]}")
print(f"  • Números en {folder_reference.split('/')[-1]}: {len(numbers_ref)} números")
print(f"    Primeros 10: {sorted(numbers_ref)[:10]}")

missing_numbers = find_missing_numbers(folder_all_images, folder_reference)
print(f"\n📊 Números faltantes (en carpeta 1 pero NO en carpeta 2): {missing_numbers[:20] if len(missing_numbers) > 20 else missing_numbers}")
print(f"   Total de faltantes: {len(missing_numbers)}")

# 2. Buscar y copiar las imágenes (restar 147 del número faltante)
if missing_numbers:
    found_files = find_and_copy_images_with_offset(
        folder_third_source,      # Buscar en la tercera carpeta
        missing_numbers,          # Números faltantes
        output_folder,            # Guardar aquí
        offset=147               # Restar 147
    )
else:
    print("\n✓ No hay números faltantes")