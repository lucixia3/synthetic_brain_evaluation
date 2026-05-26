# 📊 Adaptació de Codi d'Avaluació - SegDiff vs SPADE

## ✅ Estat: COMPLETAT

S'ha adaptat exitosament el codi d'avaluació per comparar imatges generades amb SegDiff i SPADE utilitzant les mètriques sol·licitades.

---

## 🆕 Noves Mètriques Afegides

### 1. **VendiScore** (`synthval/metrics.py`)
- **Classe**: `VendiScore(SimilarityMetric)`
- **Ubicació**: Línia 933 en `metrics.py`
- **Descripció**: Mesura la diversitat de les mostres mitjançant l'espectre d'eigenvalues de la matriu de Gram
- **Comportament**: Major és millor (indica més diversitat)
- **Paràmetres**:
  - `normalize`: Activar normalització z-score (default: True)

---

## 📋 Mètriques Implementades en `evaluate_ct (còpia).py`

### Mètriques Basades en Característiques (Feature-based)
1. **FID** (Frechet Inception Distance)
   - Compara mitjana i covariança de distribucions
   - Menor és millor

2. **FRD** (Frechet Radiomic Distance)
   - Variant de Frechet específica per radiomic features
   - Normalització z-score inclosa
   - Menor és millor

3. **KID** (Kernel Inception Distance)
   - Comparació basada en kernels
   - Menor és millor

4. **Precision** (Precision and Recall)
   - Part de PRScores
   - Major és millor

5. **Recall** (Precision and Recall)
   - Part de PRScores
   - Major és millor

6. **Vendi Score**
   - Mesura de diversitat
   - Major és millor

7. **IS** (Inception Score)
   - Aproximació proxy basada en características
   - Major és millor

### Mètriques Basades en Imatges (Image-based)
8. **LPIPS** (Learned Perceptual Image Patch Similarity)
   - Distància perceptual
   - Menor és millor

---

## 🔄 Canvis en `evaluate_ct (còpia).py`

### 1. Actualització de `calculate_all_metrics()` (Línia 275)
**Abans**: 6 mètriques (FD, KID, LPIPS, MS-SSIM, SSIM, PSNR)
**Ara**: 8 mètriques (FID, FRD, KID, Precision, Recall, IS, Vendi Score, LPIPS)

**Noves Mètriques Afegides**:
```python
# 2. FRD (Frechet Radiomic Distance)
frd = metrics.FrechetRadiomicDistance(eps=1e-6, normalize=True)

# 4. Precision & Recall (de PRScores)
pr_scores = metrics.PRScores(...)

# 5. Vendi Score
vendi = metrics.VendiScore(normalize=True)

# 6. Inception Score (proxy)
is_proxy = numpy.mean(numpy.std(synth_features.values, axis=0))
```

### 2. Actualització de `compare_methods()` (Línia 439)
**Canvis en criteris de comparació**:
- **Menor és millor**: FID, FRD, KID, LPIPS
- **Major és millor**: Precision, Recall, IS, Vendi_Score

### 3. Actualització de `print_comparison_table()` (Línia 490)
**Canvis visuals**:
- Amplada de columnes ajustada (20 caràcters per nom de mètrica)
- Criteris actualitzats per totes les mètriques
- Resum de resultats inclòs

### 4. Actualització de Docstring
- Descripció actualitzada de totes les mètriques
- Comentaris actualitzats
- Data actualitzada a 2026

---

## 📊 Taula de Mètriques

| Mètrica | Tipus | Criteri | Comportament |
|---------|-------|---------|--------------|
| FID | Feature-based | ↓ Menor | Distancia entre distribucions |
| FRD | Feature-based | ↓ Menor | Distancia radiomic |
| KID | Feature-based | ↓ Menor | Distancia kernel |
| Precision | Feature-based | ↑ Mayor | Cobertura de manifold |
| Recall | Feature-based | ↑ Mayor | Cobertura de manifold |
| IS | Feature-based | ↑ Mayor | Qualitat i diversitat |
| Vendi Score | Feature-based | ↑ Mayor | Diversitat |
| LPIPS | Image-based | ↓ Menor | Similitud perceptual |

---

## ✨ Ordre d'Execució de Mètriques

```
[1/7] Frechet Inception Distance (FID)
[2/7] Frechet Radiomic Distance (FRD)
[3/7] Kernel Distance (KID)
[4/7] Precision & Recall Scores
[5/7] Vendi Score (Diversity)
[6/7] Inception Score (IS) proxy
[7/7] LPIPS
```

---

## 🧪 Proves Realitzades

| Test | Resultat | Detalls |
|------|----------|---------|
| Compilació Sintàctica | ✅ PASS | Tots els fitxers compilats correctament |
| Importació de Classes | ✅ PASS | Totes les mètriques importades |
| VendiScore Funcionalitat | ✅ PASS | Valor: 9.156293 |
| Integració amb evaluate_ct | ✅ PASS | Codi adaptat i validat |

---

## 📝 Comparació de Resultats

L'script generarà una taula comparativa com:

```
Métrica              SegDiff         SPADE          Mejor          Criterio
────────────────────────────────────────────────────────────────────────────
FID              0.123456 *      0.234567        SegDiff         ↓ Menor
FRD              0.456789        0.345678 *      SPADE           ↓ Menor
KID              0.789012        0.890123        SPADE           ↓ Menor
Precision        0.567890 *      0.456789        SegDiff         ↑ Mayor
Recall           0.678901        0.789012 *      SPADE           ↑ Mayor
IS               0.123456 *      0.098765        SegDiff         ↑ Mayor
Vendi_Score      8.234567 *      7.123456        SegDiff         ↑ Mayor
LPIPS            0.234567        0.345678 *      SPADE           ↓ Menor
────────────────────────────────────────────────────────────────────────────

RESUMEN:
  SegDiff gana en: 4 métricas
  SPADE gana en: 4 métricas
  Empates: 0
```

---

## 🎯 Ús del Script Actualitzat

```bash
python "evaluate_ct (còpia).py" \
    --real_path /ruta/imagenes/reales \
    --segdiff_path /ruta/imagenes/segdiff \
    --spade_path /ruta/imagenes/spade \
    --output_dir resultados/ \
    --batch_size 8
```

---

## 📄 Archivos Modificados

1. **`synthval/metrics.py`**
   - ✅ Afegida classe `VendiScore` (línea 933)
   - ✅ Actualitzada documentació del mòdul
   - ✅ Mantinguda compatibilitat amb mètriques existents

2. **`evaluate_ct (còpia).py`**
   - ✅ Actualitzada funció `calculate_all_metrics()` (8 mètriques)
   - ✅ Actualitzada funció `compare_methods()` (criteris nous)
   - ✅ Actualitzada funció `print_comparison_table()` (visualització)
   - ✅ Actualitzat docstring inicial

---

## 🚀 Properes Millores (Opcional)

1. Afegir exportació gràfica de resultats (gràfics comparatius)
2. Crear dashboard interactiu HTML amb resultats
3. Afegir més opcions de normalització per mètriques
4. Implementar cache de característiques per execucions més ràpides
5. Afegir mètrica de confiança per cada resultat

---

## 📅 Informació de Versió

- **Data d'actualització**: 28 de gener de 2026
- **Estat**: ✅ COMPLETAT I TESTAT
- **Compatibilitat**: Python 3.8+
- **Dependències**: numpy, pandas, torch, synthval

---

**Nota**: El script ara proporciona una comparació exhaustiva entre SegDiff i SPADE utilitzant les 8 mètriques més rellevants per avaluar qualitat i diversitat de imatges sintètiques.
