# 🚀 Guia Ràpida d'Ús - Comparació SegDiff vs SPADE

## 📊 Comanda Bàsica

```bash
python "evaluate_ct (còpia).py" \
    --real_path /path/to/real/images \
    --segdiff_path /path/to/segdiff/images \
    --spade_path /path/to/spade/images
```

## 📋 Opcions Disponibles

```bash
--real_path PATH           : Ruta a les imatges reals (requerida)
--segdiff_path PATH        : Ruta a les imatges de SegDiff (requerida)
--spade_path PATH          : Ruta a les imatges de SPADE (requerida)
--output_dir PATH          : Directori de sortida (default: ./comparison_results/)
--batch_size INT           : Mida del batch (default: 8)
```

## 🎯 Mètriques Calculades

### 8 Mètriques Totals

#### Feature-based (6):
1. **FID** - Frechet Inception Distance (↓ menor millor)
2. **FRD** - Frechet Radiomic Distance (↓ menor millor)
3. **KID** - Kernel Inception Distance (↓ menor millor)
4. **Precision** - Precision Score (↑ major millor)
5. **Recall** - Recall Score (↑ major millor)
6. **IS** - Inception Score Proxy (↑ major millor)
7. **Vendi Score** - Diversity Metric (↑ major millor)

#### Image-based (1):
8. **LPIPS** - Learned Perceptual Distance (↓ menor millor)

## 📁 Estructura de Sortida

```
comparison_results/
├── segdiff_vs_spade_TIMESTAMP_comparison.csv    # Resultats en CSV
├── segdiff_vs_spade_TIMESTAMP_comparison.json   # Metadades JSON
└── segdiff_vs_spade_TIMESTAMP_temp/             # Imatges processades (temporal)
```

## 📊 Exemple de Sortida

```
═══════════════════════════════════════════════════════════════════════════════
TABLA COMPARATIVA DE RESULTADOS
═══════════════════════════════════════════════════════════════════════════════

Imágenes reales: 50
Imágenes SegDiff: 50
Imágenes SPADE: 50
Extractor: RadDino (microsoft/rad-dino)

────────────────────────────────────────────────────────────────────────────────
Métrica              SegDiff         SPADE          Mejor          Criterio
────────────────────────────────────────────────────────────────────────────────
FID                  0.123456 *      0.234567       SegDiff        ↓ Menor
FRD                  0.456789        0.345678 *     SPADE          ↓ Menor
KID                  0.789012        0.890123       SPADE          ↓ Menor
Precision            0.567890 *      0.456789       SegDiff        ↑ Mayor
Recall               0.678901        0.789012 *     SPADE          ↑ Mayor
IS                   0.123456 *      0.098765       SegDiff        ↑ Mayor
Vendi_Score          8.234567 *      7.123456       SegDiff        ↑ Mayor
LPIPS                0.234567        0.345678 *     SPADE          ↓ Menor
────────────────────────────────────────────────────────────────────────────────

RESUMEN:
  SegDiff gana en: 4 métricas
  SPADE gana en: 4 métricas
  Empates: 0
```

## 🔧 Importar Mètriques en Python

```python
import sys
sys.path.insert(0, '/ruta/a/SynthVal-main')

from synthval.metrics import (
    FrechetDistance,           # FID
    FrechetRadiomicDistance,   # FRD
    KernelDistance,            # KID
    PRScores,                  # Precision & Recall
    VendiScore,                # Diversity
    LPIPSMetric                # LPIPS
)

# Exemple: Calcular FRD
import pandas as pd

real_df = pd.read_csv("real_features.csv")
synth_df = pd.read_csv("synth_features.csv")

frd_metric = FrechetRadiomicDistance(eps=1e-6, normalize=True)
frd_value = frd_metric.calculate(real_df, synth_df)

print(f"FRD: {float(frd_value):.6f}")
```

## 📈 Interpretació de Resultats

### Mètriques on Menor és Millor (↓)
- **FID/FRD/KID/LPIPS**: Menor valor = millor semblança entre distribucions
- Un valor de 0 seria perfecte (però impossível en pràctica)

### Mètriques on Major és Millor (↑)
- **Precision/Recall/IS/Vendi_Score**: Major valor = millor qualitat/diversitat
- Valors més propers a 1.0 són millors

## 🐛 Resolució de Problemes

### Error: "ModuleNotFoundError: No module named 'synthval'"
```bash
# Assegura't que ets al directori correcte i que synthval_env està activa
cd /Users/janacasaupueyo/Desktop/SynthVal-main
source synthval_env/bin/activate
```

### Error: "No se pudieron importar los módulos de synthval"
```bash
# Instal·la les dependències necessàries
pip install numpy pandas scipy torch lpips dcor
```

### Error: "No se encontraron imágenes válidas"
- Verifica que els directori existeixen
- Verifica que les imatges estan en formats vàlids (.png, .jpg, .tiff, etc.)

## 💾 Arxius Clau Modificats

| Fitxer | Canvi | Data |
|--------|-------|------|
| `synthval/metrics.py` | Afegida classe VendiScore | 28/01/2026 |
| `evaluate_ct (còpia).py` | Actualitzada amb 8 mètriques | 28/01/2026 |

## 📚 Documentació Addicional

- [ADAPTATION_SUMMARY.md](ADAPTATION_SUMMARY.md) - Resum detallat dels canvis
- [docs/frd_documentation.md](docs/frd_documentation.md) - Documentació de FRD
- [examples/frd_example.py](examples/frd_example.py) - Exemples de FRD

## ✅ Checklist Previst per a Execució

- [ ] Verificar que els directori de imatges existeixen
- [ ] Verificar format de les imatges (PNG/JPG/TIFF)
- [ ] Activar l'entorn virtual: `source synthval_env/bin/activate`
- [ ] Executar comparació: `python "evaluate_ct (còpia).py" --real_path ... --segdiff_path ... --spade_path ...`
- [ ] Revisar resultats en `comparison_results/`

---

**Data**: 28 de gener de 2026
**Versió**: 2.0 (Amb 8 mètriques)
**Estat**: ✅ Operacional
