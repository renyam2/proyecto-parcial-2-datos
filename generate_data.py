#!/usr/bin/env python3
"""
generate_data.py — Generación de los datos del Proyecto Parcial 2.

Este script ejecuta EXCLUSIVAMENTE el pipeline de datos (Fases 1–3):

    Fase 1 (ETL)         src/etl_*.py        -> data/*.csv
    Fase 2 (caracterización) src/phase2_*.py  -> figures/*.png + stats_*.json
    Fase 3 (entrenamiento)  src/phase3_*.py   -> figures/*.png + stats_*_fase3.json

NO genera el reporte final (el PDF). Para construir el documento, usar
`src/build_report.py` — ese es un paso aparte, no parte de este pipeline.

Requiere las bases de datos fuente en la raíz del repositorio (ver README):

    fintech_fraud.db       -> data/fintech_transacciones.csv
    smart_grid_energy.db   -> data/grid_lecturas.csv
    ecommerce_churn_ltv.db -> data/ecommerce_usuarios.csv

Uso:
    .venv/bin/python generate_data.py            # pipeline completo
    .venv/bin/python generate_data.py --fase etl     # solo Fase 1
    .venv/bin/python generate_data.py --fase 2        # solo Fase 2
    .venv/bin/python generate_data.py --fase 3        # solo Fase 3
    .venv/bin/python generate_data.py --dry-run       # solo muestra los comandos

Salidas (archivos generados):
    data/fintech_transacciones.csv
    data/grid_lecturas.csv
    data/ecommerce_usuarios.csv
    figures/figA_*.png, figures/figB_*.png, figures/figC_*.png
    stats_fintech.json, stats_grid.json, stats_churn.json
    stats_fintech_fase3.json, stats_grid_fase3.json, stats_churn_fase3.json
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

# (etiqueta humana, fase, script) — el orden importa: los datos feedin al análisis,
# y los análisis alimentan al entrenamiento.
STEPS = [
    ("Fase 1 · ETL fintech",   "etl", "etl_fintech.py"),
    ("Fase 1 · ETL smart grid", "etl", "etl_grid.py"),
    ("Fase 1 · ETL ecommerce", "etl", "etl_ecommerce.py"),
    ("Fase 2 · Caracterización fintech",   "fase2", "phase2_fintech.py"),
    ("Fase 2 · Caracterización smart grid", "fase2", "phase2_grid.py"),
    ("Fase 2 · Caracterización ecommerce",  "fase2", "phase2_churn.py"),
    ("Fase 3 · Entrenamiento fintech",   "fase3", "phase3_fintech.py"),
    ("Fase 3 · Entrenamiento smart grid", "fase3", "phase3_grid.py"),
    ("Fase 3 · Entrenamiento ecommerce",  "fase3", "phase3_churn.py"),
]

EXPECTED = {
    "etl":   [ROOT / "data" / "fintech_transacciones.csv",
              ROOT / "data" / "grid_lecturas.csv",
              ROOT / "data" / "ecommerce_usuarios.csv"],
    "fase2": [ROOT / "stats_fintech.json", ROOT / "stats_grid.json", ROOT / "stats_churn.json"],
    "fase3": [ROOT / "stats_fintech_fase3.json", ROOT / "stats_grid_fase3.json",
              ROOT / "stats_churn_fase3.json"],
}


def run_step(label, fase, script, python):
    path = SRC / script
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el script: {path}")
    cmd = [python, str(path)]
    print(f"\n=== {label} ===")
    print(f"  $ {' '.join(cmd)}  (cwd={ROOT})")
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{script} falló con código de salida {proc.returncode}")


def print_summary():
    files = sorted((ROOT / "data").glob("*.csv")) + sorted((ROOT / "figures").glob("*.png"))
    files += [f for f in ROOT.glob("stats_*.json")]
    total = sum(f.stat().st_size for f in files)
    print("\n=== Salidas generadas ===")
    shown = 0
    for f in files:
        size_mb = f.stat().st_size / 1_000_000
        print(f"  {f.relative_to(ROOT)}  ({size_mb:.1f} MB)")
        shown += 1
    print(f"\nTotal: {shown} archivos · {total / 1_000_000:.1f} MB")


def main():
    ap = argparse.ArgumentParser(
        description="Genera los datos del Proyecto Parcial 2 (Fase 1 ETL, Fase 2 "
                    "caracterización, Fase 3 entrenamiento). No genera el reporte final.")
    ap.add_argument("--fase", choices=["etl", "fase2", "fase3"],
                    default=None,
                    help="Ejecutar únicamente una fase (por defecto: las tres).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Mostrar los comandos que se ejecutarían sin ejecutarlos.")
    args = ap.parse_args()

    steps = [(l, f, s) for l, f, s in STEPS if args.fase is None or f == args.fase]
    python = sys.executable  # mismo intérprete que corre este script (el venv)

    print("=" * 70)
    print("PROYECTO PARCIAL 2 — GENERACIÓN DE DATOS (sin el reporte)")
    print(f"Raíz del proyecto : {ROOT}")
    print(f"Pasos a ejecutar  : {len(steps)}")
    print("=" * 70)

    if args.dry_run:
        for label, fase, script in steps:
            print(f"  {label}\n    $ {python} {SRC / script}")
        print("\n--dry-run: no se ejecutó ningún paso.")
        return 0

    # crear carpetas de salida
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    for label, fase, script in steps:
        run_step(label, fase, script, python)

    # verificar salidas esperadas
    print("\n=== Verificación de salidas ===")
    ok = True
    for fase, expected in EXPECTED.items():
        if args.fase is not None and fase != args.fase:
            continue
        for f in expected:
            if not f.exists() or f.stat().st_size == 0:
                print(f"  [FALTA] {f.relative_to(ROOT)}")
                ok = False
            else:
                print(f"  [OK]    {f.relative_to(ROOT)} ({f.stat().st_size:,} bytes)")

    print_summary()

    if not ok:
        print("\nERROR: algunos archivos de salida no se generaron.", file=sys.stderr)
        return 1
    print("\nProceso de generación de datos completado correctamente.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
