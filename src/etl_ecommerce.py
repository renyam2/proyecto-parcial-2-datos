"""
Fase 1 - ETL: ecommerce_churn_ltv.db
Objetivo: tabla por usuario con agregados para preguntas B1-B3.

Pasos (solo los indicados/necesarios):
1. Normalización de canal_adquisicion (casing/espacios) -> strip + lower.
2. Limpieza de filas corruptas:
   - sesiones_web: duracion_seg fuera de [0, 86400] o paginas_vistas < 0.
   - ordenes_compra: total_pagado fuera de (0, 900000) o
     calificacion_estrellas fuera de [0, 5].
   - usuarios: edad fuera de [0, 120] -> NaN (el usuario se conserva).
3. Agregados por usuario (variables nombradas en B1 + contextuales):
   - Navegación: n_sesiones, tasa_rebote, duracion_promedio_sesion,
     paginas_promedio_sesion.
   - Logística/compras: n_ordenes, total_pagado (LTV), dias_envio (media),
     tasa_devoluciones, calificacion_promedio.
4. `riesgo_abandono` NO se modifica (etiqueta original 0/1/2).
"""
import sqlite3
import numpy as np
import pandas as pd

DB = "ecommerce_churn_ltv.db"
OUT = "data/ecommerce_usuarios.csv"

con = sqlite3.connect(DB)
usu = pd.read_sql("SELECT * FROM usuarios", con)
ses = pd.read_sql("SELECT * FROM sesiones_web", con)
ord_ = pd.read_sql("SELECT * FROM ordenes_compra", con)
con.close()

print(f"usuarios: {len(usu)}, sesiones: {len(ses)}, ordenes: {len(ord_)}")

usu["canal_adquisicion"] = usu["canal_adquisicion"].str.strip().str.lower()
bad_edad = (usu["edad"] < 0) | (usu["edad"] > 120) | usu["edad"].isna()
print(f"usuarios con edad invalida -> NaN: {bad_edad.sum()}")
usu.loc[bad_edad, "edad"] = np.nan

bad_ses = ((ses["duracion_seg"] < 0) | (ses["duracion_seg"] > 86400)
           | (ses["paginas_vistas"] < 0))
print(f"sesiones corruptas descartadas: {bad_ses.sum()}")
ses = ses[~bad_ses]

bad_ord = ((ord_["total_pagado"] <= 0) | (ord_["total_pagado"] >= 900000)
           | (ord_["calificacion_estrellas"] < 0)
           | (ord_["calificacion_estrellas"] > 5))
print(f"ordenes corruptas descartadas: {bad_ord.sum()}")
ord_ = ord_[~bad_ord]

agg_ses = ses.groupby("user_id").agg(
    n_sesiones=("session_id", "count"),
    tasa_rebote=("rebote", "mean"),
    duracion_promedio_sesion=("duracion_seg", "mean"),
    paginas_promedio_sesion=("paginas_vistas", "mean"),
)
agg_ord = ord_.groupby("user_id").agg(
    n_ordenes=("order_id", "count"),
    total_pagado=("total_pagado", "sum"),
    dias_envio=("dias_envio", "mean"),
    tasa_devoluciones=("devuelto", "mean"),
    calificacion_promedio=("calificacion_estrellas", "mean"),
)

df = usu.merge(agg_ses, on="user_id", how="left").merge(agg_ord, on="user_id", how="left")
for c in ["n_sesiones", "n_ordenes"]:
    df[c] = df[c].fillna(0).astype(int)
print(f"usuarios sin sesiones: {(df['n_sesiones'] == 0).sum()}, "
      f"sin ordenes: {(df['n_ordenes'] == 0).sum()}")

df.to_csv(OUT, index=False)
print(f"filas finales: {len(df)} -> {OUT}")
print(df["canal_adquisicion"].value_counts().to_dict())
print(df["riesgo_abandono"].value_counts().sort_index().to_dict())
