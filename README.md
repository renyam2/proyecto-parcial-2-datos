# Proyecto Parcial 2 — Generación de datos

**Repositorio:** [https://github.com/renyam2/proyecto-parcial-2-datos](https://github.com/renyam2/proyecto-parcial-2-datos)

**Curso:** EXTRACCIÓN DE CONOCIMIENTO EN BASES DE DATOS
**Docente:** M.C.C. Emmanuel Martínez Hernández
**Alumno:** Ramírez Ramírez Elian Eduardo — No. de matrícula: 2023371006

Este repositorio genera **únicamente los datos** del Proyecto Parcial 2
(Fase 1: ETL · Fase 2: caracterización · Fase 3: entrenamiento).
**No genera el reporte final** (PDF) — eso vive en otro repositorio.
Para el documento ver el repositorio del reporte; aquí solo se produce
los datos procesados, figuras y estadísticas.

**Dominios analizados**

| Dominio | BD fuente | Salida | Preguntas |
|---------|-----------|--------|-----------|
| Fintech | `fintech_fraud.db` | `data/fintech_transacciones.csv` | A1–A3 (fraude) |
| Smart Grid | `smart_grid_energy.db` | `data/grid_lecturas.csv` | C1–C3 (demanda/sobrecarga) |
| E-commerce | `ecommerce_churn_ltv.db` | `data/ecommerce_usuarios.csv` | B1–B3 (abandono/churn) |

## 1. Estructura del repositorio

```
.
├── README.md               # este archivo
├── generate_data.py        # script único de generación de datos (Fases 1–3)
├── .gitignore              # archivos excluidos (venv, DBs, data/, PDFs)
├── src/                    # código fuente del pipeline
│   ├── etl_fintech.py      # Fase 1 — ETL fintech
│   ├── etl_grid.py         # Fase 1 — ETL smart grid
│   ├── etl_ecommerce.py    # Fase 1 — ETL ecommerce
│   ├── phase2_fintech.py   # Fase 2 — caracterización fintech
│   ├── phase2_grid.py      # Fase 2 — caracterización smart grid
│   ├── phase2_churn.py     # Fase 2 — caracterización ecommerce
│   ├── phase3_fintech.py   # Fase 3 — entrenamiento fintech
│   ├── phase3_grid.py      # Fase 3 — entrenamiento smart grid
│   ├── phase3_churn.py     # Fase 3 — entrenamiento ecommerce
│   └── nn_util.py          # red neuronal compartida (NumPy + Adam)
├── figures/                # figuras generadas (Fig. 1–12)
│   ├── figA_*.png          # fintech
│   ├── figB_*.png          # ecommerce
│   └── figC_*.png          # smart grid
└── stats_*.json            # estadísticas de Fase 2 y Fase 3
```

**Archivos excluidos (no se versionan)**

| Archivo | Razón |
|---------|-------|
| `*.db` (3 bases fuente, ~1 GB en total) | Superan el límite de archivos de GitHub (100 MB). Se requiere para ejecutar el pipeline. |
| `data/` (~1 GB de CSVs generados) | Salida regenerable con `generate_data.py`; no apto para git. |
| `.venv/` | Entorno virtual; no portable. |
| `*.pdf` / `uteq-logo-*.webp` | Documentos del proyecto (enunciado/reporte y logo de portada), no datos. |

## 2. Entorno y dependencias

Python 3.14 (venv incluido localmente):

- `pandas` ≥ 3.1
- `scikit-learn` ≥ 1.9
- `xgboost` ≥ 3.4
- `matplotlib` ≥ 3.11

Instalar:

```bash
python3 -m venv .venv
.venv/bin/pip install pandas scikit-learn xgboost matplotlib
```

## 3. Uso

Los tres dominios requieren las **bases de datos fuente** en la raíz del
repositorio (ver tabla superior). Con la venv activa:

```bash
# Pipeline completo (Fases 1 → 2 → 3)
.venv/bin/python generate_data.py

# Solo una fase
.venv/bin/python generate_data.py --fase etl
.venv/bin/python generate_data.py --fase fase2
.venv/bin/python generate_data.py --fase fase3

# Mostrar los comandos sin ejecutarlos
.venv/bin/python generate_data.py --dry-run
```

El script imprime el progreso paso a paso, verifica las salidas esperadas
(`[OK]` / `[FALTA]`) y aborta con código de salida 1 si algo falla.

Salidas generadas (no versionadas):

```
data/fintech_transacciones.csv     # Fase 1
data/grid_lecturas.csv             # Fase 1
data/ecommerce_usuarios.csv        # Fase 1
figures/figA_*.png                 # Fases 2 y 3
figures/figB_*.png                 # Fase 2
figures/figC_*.png                 # Fase 2 y 3
stats_fintech.json                 # Fase 2
stats_grid.json                    # Fase 2
stats_churn.json                   # Fase 2
stats_fintech_fase3.json           # Fase 3
stats_grid_fase3.json              # Fase 3
stats_churn_fase3.json             # Fase 3
```

## 4. Notas

- El pipeline es determinístico (`random_state=42`, semilla 42 en la NN).
- `generate_data.py` **no** ejecuta `src/build_report.py`: la generación del
  reporte es un paso aparte.
- La ejecución completa toma de orden de minutos (el entrenamiento de la NN
  de fintech es la parte más pesada).
