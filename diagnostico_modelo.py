"""Diagnóstico del modelo. Uso:
    python diagnostico_modelo.py                      # último modelo_nba_v*.pkl, desde ~25 días tras el inicio
    python diagnostico_modelo.py --modelo modelo_nba_v3.pkl --desde 2026-11-15

1) DERIVA: compara la media/desviación de cada feature HOY contra las del entrenamiento
   (v4: `stats_entrenamiento` del .pkl; v3: el StandardScaler). Si no coinciden, la feature
   se calcula distinto en producción que al entrenar, o la liga cambió.
2) BACKTEST: reconstruye cada juego ya jugado con datos anteriores a su fecha y compara el
   modelo contra reglas triviales. No hay historial de lesiones: IMPACTO_BAJAS queda en 0.
   Si el modelo se entrenó con juegos de esta misma temporada, no es 100% fuera de muestra.
"""
import argparse
import glob
import os
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
import nba_core as core  # noqa: E402
import nba_utils as U  # noqa: E402

warnings.filterwarnings("ignore")


class _Captura:
    """Envuelve el modelo para quedarse con las features exactas que calcula la app."""
    def __init__(self, modelo):
        self.modelo, self.X = modelo, []

    def predict_proba(self, X):
        self.X.append(X.copy())
        return self.modelo.predict_proba(X)


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ultimo_modelo() -> str:
    archivos = glob.glob(os.path.join(RAIZ, "modelo_nba_v*.pkl"))
    if not archivos:
        sys.exit("No hay ningún modelo_nba_v*.pkl en la carpeta.")
    return max(archivos, key=lambda f: int(re.search(r"_v(\d+)", f).group(1)))


def stats_de_entrenamiento(paquete, feats) -> pd.DataFrame:
    """media y desviación de cada feature durante el entrenamiento."""
    if "stats_entrenamiento" in paquete:                      # modelos v4+
        return pd.DataFrame(paquete["stats_entrenamiento"]).T.loc[feats]
    sc = paquete["modelo"].named_steps["standardscaler"]      # modelos v1-v3 (Pipeline con scaler)
    return pd.DataFrame({"mean": sc.mean_, "std": sc.scale_}, index=feats)


def main(ruta_modelo=None, desde=None):
    ruta_modelo = ruta_modelo or ultimo_modelo()
    paquete = joblib.load(ruta_modelo)
    modelo, feats = paquete["modelo"], paquete["features"]
    ent = stats_de_entrenamiento(paquete, feats)

    eq = U.limpiar_equipos(pd.read_csv(os.path.join(RAIZ, "cache_equipos.csv")))
    jg = U.limpiar_jugadores(pd.read_csv(os.path.join(RAIZ, "cache_jugadores.csv")))

    desde = desde or (pd.to_datetime(eq["GAME_DATE"]).min() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")
    es_local = eq["MATCHUP"].fillna("").str.contains(r"vs\.")
    es_visita = eq["MATCHUP"].fillna("").str.contains("@")
    loc = eq[es_local][["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "WL"]].rename(
        columns={"TEAM_ABBREVIATION": "LOC", "WL": "WL_LOC"})
    vis = eq[es_visita][["GAME_ID", "TEAM_ABBREVIATION"]].rename(columns={"TEAM_ABBREVIATION": "VIS"})
    todos = loc.merge(vis, on="GAME_ID")
    juegos = todos[todos["GAME_DATE"] >= desde].sort_values("GAME_DATE")

    print(f"Modelo: {os.path.basename(ruta_modelo)} | entrenado con {paquete.get('n_partidos', '?')} partidos")
    if "metricas_test" in paquete:
        m = paquete["metricas_test"]
        print("Métricas de test guardadas en el .pkl: " + ", ".join(f"{k}={float(v):.4f}" for k, v in m.items()))
    print(f"Juegos a evaluar desde {desde}: {len(juegos)} "
          f"({eq['GAME_ID'].nunique() - len(todos)} juegos sin dato de local/visitante omitidos)")
    if juegos.empty:
        return

    cap = _Captura(modelo)
    pq, filas = {**paquete, "modelo": cap}, []          # {**paquete}: conserva elo_inicio_temporada, etc.
    for fecha, g in juegos.groupby("GAME_DATE"):
        datos = core.preparar_datos(eq, jg, fecha)      # solo juegos anteriores a `fecha`
        for r in g.itertuples():
            if r.LOC in datos.stats_eq.index and r.VIS in datos.stats_eq.index:
                core.calcular_probabilidad(pq, datos, r.LOC, r.VIS, [], [], fecha)
                filas.append(int(r.WL_LOC == "W"))
    X, y = pd.concat(cap.X, ignore_index=True)[feats], np.array(filas)

    # ---------------- 1) Deriva ----------------
    t = pd.DataFrame({"media_entren": ent["mean"], "media_hoy": X.mean(), "desv_entren": ent["std"], "desv_hoy": X.std()})
    t["z_media"] = (t.media_hoy - t.media_entren) / t.desv_entren
    t["ratio_desv"] = t.desv_hoy / t.desv_entren
    mal = t[(t.z_media.abs() > 0.5) | (t.ratio_desv < 0.6) | (t.ratio_desv > 1.7)]
    print(f"\n=== 1) DERIVA: {len(mal)} de {len(feats)} features no se parecen a las del entrenamiento ===")
    print(mal.round(2).to_string() if len(mal) else "ninguna")

    # ---------------- 2) Backtest ----------------
    p = modelo.predict_proba(X)[:, 1]
    rng = np.random.default_rng(0)

    def ic(aciertos):
        m = [aciertos[rng.integers(0, len(aciertos), len(aciertos))].mean() for _ in range(3000)]
        return f"[{np.percentile(m, 2.5):.0%}, {np.percentile(m, 97.5):.0%}]"

    reglas = {"modelo": ((p >= 0.5) == y).astype(float),
              "regla 'mejor NET_RTG_15'": ((X["DIF_NET_RTG_15"].values > 0) == y).astype(float)}
    if "DIF_ELO" in X.columns:
        reglas["regla 'mejor Elo'"] = ((X["DIF_ELO"].values > 0) == y).astype(float)
    reglas["'siempre local'"] = y.astype(float)

    print(f"\n=== 2) BACKTEST ({len(y)} juegos, sin bajas históricas) ===")
    print(f"  Local ganó realmente: {y.mean():.1%} | el modelo predijo en promedio: {p.mean():.1%}")
    for nombre, ac in reglas.items():
        print(f"  Accuracy {nombre:<26} {ac.mean():.1%}  IC95% {ic(ac)}")
    print(f"  Log-loss modelo {logloss(p, y):.3f} | moneda 50/50 {logloss(np.full(len(y), .5), y):.3f}"
          f" | Brier modelo {np.mean((p - y) ** 2):.3f} (azar 0.250)")
    tabla = pd.DataFrame({"p": p, "y": y, "tramo": pd.cut(p, [0, .4, .5, .6, .7, 1])})
    print("\n  Calibración (prob_media debería parecerse a gano_local):")
    print(tabla.groupby("tramo", observed=True).agg(n=("p", "size"), prob_media=("p", "mean"),
                                                    gano_local=("y", "mean")).round(2).to_string())
    print("\n  Con pocos juegos los intervalos son anchos: no saques conclusiones con menos de ~300.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Diagnóstico del modelo NBA")
    ap.add_argument("--modelo", help="ruta a un modelo_nba_v*.pkl (por defecto, el de versión más alta)")
    ap.add_argument("--desde", help="fecha inicial YYYY-MM-DD del backtest")
    args = ap.parse_args()
    main(args.modelo, args.desde)
