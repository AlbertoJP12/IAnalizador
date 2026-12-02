"""Diagnóstico del modelo. Uso:  python diagnostico_modelo.py [YYYY-MM-DD]

1) DERIVA: compara la media/desviación de cada feature HOY contra las que vio el modelo al
   entrenar (el StandardScaler las guarda). Si no coinciden, la feature se calcula distinto
   en producción que en el entrenamiento, o la liga cambió.
2) BACKTEST: reconstruye cada juego ya jugado usando solo datos anteriores a su fecha y
   compara el modelo contra reglas triviales. OJO: no hay historial de lesiones, así que
   IMPACTO_BAJAS queda en 0 en el backtest.
"""
import os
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


def main(desde=None):
    paquete = joblib.load(os.path.join(RAIZ, "modelo_nba_v3.pkl"))
    modelo, feats = paquete["modelo"], paquete["features"]
    sc = modelo.named_steps["standardscaler"]
    eq = U.limpiar_equipos(pd.read_csv(os.path.join(RAIZ, "cache_equipos.csv")))
    jg = U.limpiar_jugadores(pd.read_csv(os.path.join(RAIZ, "cache_jugadores.csv")))

    desde = desde or (pd.to_datetime(eq["GAME_DATE"]).min() + pd.Timedelta(days=25)).strftime("%Y-%m-%d")
    es_local = eq["MATCHUP"].fillna("").str.contains(r"vs\.")
    es_visita = eq["MATCHUP"].fillna("").str.contains("@")
    loc = eq[es_local][["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "WL"]].rename(
        columns={"TEAM_ABBREVIATION": "LOC", "WL": "WL_LOC"})
    vis = eq[es_visita][["GAME_ID", "TEAM_ABBREVIATION"]].rename(columns={"TEAM_ABBREVIATION": "VIS"})
    juegos = loc.merge(vis, on="GAME_ID").query("GAME_DATE >= @desde").sort_values("GAME_DATE")
    sin_local = eq["GAME_ID"].nunique() - len(loc.merge(vis, on="GAME_ID"))
    print(f"Modelo entrenado con {int(sc.n_samples_seen_)} partidos | juegos a evaluar desde {desde}: {len(juegos)}"
          f" ({sin_local} juegos sin dato de local/visitante omitidos)")
    if juegos.empty:
        return

    cap = _Captura(modelo)
    pq, filas = {"modelo": cap, "features": feats}, []
    for fecha, g in juegos.groupby("GAME_DATE"):
        datos = core.preparar_datos(eq, jg, fecha)      # solo juegos anteriores a `fecha`
        for r in g.itertuples():
            if r.LOC in datos.stats_eq.index and r.VIS in datos.stats_eq.index:
                core.calcular_probabilidad(pq, datos, r.LOC, r.VIS, [], [], fecha)
                filas.append(int(r.WL_LOC == "W"))
    X, y = pd.concat(cap.X, ignore_index=True)[feats], np.array(filas)

    # ---------------- 1) Deriva ----------------
    mu, sd = pd.Series(sc.mean_, index=feats), pd.Series(sc.scale_, index=feats)
    t = pd.DataFrame({"media_entren": mu, "media_hoy": X.mean(), "desv_entren": sd, "desv_hoy": X.std(),
                      "z_media": (X.mean() - mu) / sd, "ratio_desv": X.std() / sd})
    mal = t[(t.z_media.abs() > 0.5) | (t.ratio_desv < 0.6) | (t.ratio_desv > 1.7)]
    print(f"\n=== 1) DERIVA: {len(mal)} de {len(feats)} features no se parecen a las del entrenamiento ===")
    print(mal.round(2).to_string() if len(mal) else "ninguna")

    # ---------------- 2) Backtest ----------------
    p = modelo.predict_proba(X)[:, 1]
    rng = np.random.default_rng(0)
    def ic(aciertos):
        m = [aciertos[rng.integers(0, len(aciertos), len(aciertos))].mean() for _ in range(3000)]
        return f"[{np.percentile(m, 2.5):.0%}, {np.percentile(m, 97.5):.0%}]"
    ac_modelo = ((p >= 0.5) == y).astype(float)
    ac_net = ((X["DIF_NET_RTG_15"].values > 0) == y).astype(float)
    ac_loc = y.astype(float)
    print(f"\n=== 2) BACKTEST ({len(y)} juegos, sin bajas históricas) ===")
    print(f"  Local ganó realmente: {y.mean():.1%} | el modelo predijo en promedio: {p.mean():.1%}")
    print(f"  Accuracy modelo:               {ac_modelo.mean():.1%}  IC95% {ic(ac_modelo)}")
    print(f"  Accuracy 'mejor NET_RTG_15':   {ac_net.mean():.1%}  IC95% {ic(ac_net)}   <- regla trivial")
    print(f"  Accuracy 'siempre local':      {ac_loc.mean():.1%}")
    print(f"  Log-loss modelo {logloss(p, y):.3f} | moneda 50/50 {logloss(np.full(len(y), .5), y):.3f}"
          f" | Brier modelo {np.mean((p - y) ** 2):.3f} (azar 0.250)")
    tabla = pd.DataFrame({"p": p, "y": y, "tramo": pd.cut(p, [0, .4, .5, .6, .7, 1])})
    print("\n  Calibración (prob_media debería parecerse a gano_local):")
    print(tabla.groupby("tramo", observed=True).agg(n=("p", "size"), prob_media=("p", "mean"),
                                                    gano_local=("y", "mean")).round(2).to_string())
    print("\n  Con pocos juegos los intervalos son anchos: no saques conclusiones con menos de ~300.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

