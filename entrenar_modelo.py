import os
import time
import joblib
import numpy as np
import pandas as pd
from collections import deque, defaultdict
from nba_api.stats.endpoints import leaguegamelog, playergamelogs
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, brier_score_loss

TEMPORADAS = ["2023-24", "2024-25", "2025-26", "2026-27"]
CARPETA_HIST = "datos_historicos"
ARCHIVO_SALIDA = "modelo_nba_v4.pkl"


# --- 1. DESCARGA CON CACHÉ LOCAL ---
def descargar_temporadas():
    os.makedirs(CARPETA_HIST, exist_ok=True)
    dfs_eq, dfs_jug = [], []

    for temp in TEMPORADAS:
        f_eq = os.path.join(CARPETA_HIST, f"equipos_{temp}.csv")
        f_jug = os.path.join(CARPETA_HIST, f"jugadores_{temp}.csv")

        # La temporada actual siempre se refresca; las pasadas se leen de caché
        if os.path.exists(f_eq) and os.path.exists(f_jug) and temp != TEMPORADAS[-1]:
            print(f"[Caché] Cargando temporada {temp}...")
            df_e = pd.read_csv(f_eq)
            df_j = pd.read_csv(f_jug)
        else:
            print(f"[NBA.com] Descargando temporada {temp}...")
            df_e = leaguegamelog.LeagueGameLog(
                season=temp, season_type_all_star="Regular Season", timeout=30
            ).get_data_frames()[0]
            time.sleep(1.2)
            df_j = playergamelogs.PlayerGameLogs(
                season_nullable=temp, season_type_nullable="Regular Season", timeout=30
            ).get_data_frames()[0]
            time.sleep(1.2)

            df_e["SEASON"] = temp
            df_j["SEASON"] = temp
            df_e.to_csv(f_eq, index=False)
            df_j.to_csv(f_jug, index=False)

        dfs_eq.append(df_e)
        dfs_jug.append(df_j)

    eq = pd.concat(dfs_eq, ignore_index=True)
    jug = pd.concat(dfs_jug, ignore_index=True)
    return eq, jug


# --- 2. PREPARACIÓN SIN FUGAS DE INFORMACIÓN ---
def construir_dataset(df_eq: pd.DataFrame, df_jug: pd.DataFrame):
    eq = df_eq.copy()
    eq["GAME_ID"] = eq["GAME_ID"].astype(str)
    eq["GAME_DATE"] = pd.to_datetime(eq["GAME_DATE"], format="mixed")
    eq["GANO"] = (eq["WL"] == "W").astype(int)
    eq["ES_LOCAL"] = eq["MATCHUP"].str.contains("vs.", regex=False).astype(int)

    eq["POSESIONES"] = (eq["FGA"] + 0.44 * eq["FTA"] - eq["OREB"] + eq["TOV"]).clip(lower=1.0)
    eq["OFF_RTG"] = 100.0 * (eq["PTS"] / eq["POSESIONES"])
    eq["TS_PCT"] = eq["PTS"] / (2.0 * (eq["FGA"] + 0.44 * eq["FTA"]).clip(lower=1.0))

    # Cruzar con el rival del mismo partido para obtener DEF_RTG real
    riv = eq[["GAME_ID", "TEAM_ABBREVIATION", "OFF_RTG"]].rename(
        columns={"TEAM_ABBREVIATION": "RIVAL", "OFF_RTG": "DEF_RTG"}
    )
    eq = eq.merge(riv, on="GAME_ID")
    eq = eq[eq["TEAM_ABBREVIATION"] != eq["RIVAL"]].copy()
    eq["NET_RTG"] = eq["OFF_RTG"] - eq["DEF_RTG"]
    eq = eq.sort_values(["TEAM_ABBREVIATION", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    # Medias móviles estrictamente pasadas (.shift(1)) por equipo
    metricas = ["OFF_RTG", "DEF_RTG", "NET_RTG", "TS_PCT", "GANO"]
    for w in (5, 15):
        for m in metricas:
            eq[f"{m}_{w}"] = (
                eq.groupby("TEAM_ABBREVIATION")[m]
                .transform(lambda s: s.shift(1).rolling(w, min_periods=3).mean())
            )

    # Split de rendimiento específico según condición (Local en casa / Visitante fuera)
    eq["NET_SPLIT_10"] = (
        eq.groupby(["TEAM_ABBREVIATION", "ES_LOCAL"])["NET_RTG"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    )

    # Días de descanso reales
    eq["DIAS_DESCANSO"] = (
        eq.groupby("TEAM_ABBREVIATION")["GAME_DATE"].diff().dt.days.fillna(3).clip(1, 7)
    )
    eq["ES_B2B"] = (eq["DIAS_DESCANSO"] == 1).astype(int)

    # Preparar Game Score de jugadores
    jug = df_jug.copy()
    jug["GAME_ID"] = jug["GAME_ID"].astype(str)
    jug["GAME_DATE"] = pd.to_datetime(jug["GAME_DATE"], format="mixed")
    jug["GMSC"] = (
        jug["PTS"] + 0.4 * jug["FGM"] - 0.7 * jug["FGA"]
        - 0.4 * (jug["FTA"] - jug["FTM"]) + 0.7 * jug["OREB"]
        + 0.3 * jug["DREB"] + jug["STL"] + 0.7 * jug["AST"]
        + 0.7 * jug["BLK"] - 0.4 * jug["PF"] - jug["TOV"]
    )
    jug_por_partido = {
        (gid, ab): grp[["PLAYER_ID", "GMSC"]].values.tolist()
        for (gid, ab), grp in jug.groupby(["GAME_ID", "TEAM_ABBREVIATION"])
    }

    # Unir fila Local vs Visitante
    locales = eq[eq["ES_LOCAL"] == 1].copy()
    visitantes = eq[eq["ES_LOCAL"] == 0].copy()
    partidos = locales.merge(visitantes, on=["GAME_ID", "GAME_DATE", "SEASON"], suffixes=("_LOC", "_VIS"))
    partidos = partidos.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    # Recorrido cronológico para Elo dinámico + Fuerza Activa / Bajas sin fuga ni traspasos duplicados
    elo = defaultdict(lambda: 1500.0)
    hist_gmsc = defaultdict(lambda: deque(maxlen=15))
    ultimo_eq_jug = {}
    ultima_fecha_jug = {}
    temporada_actual = None
    elo_inicio_temporada = {}

    elo_loc_l, elo_vis_l = [], []
    f_act_loc_l, imp_loc_l = [], []
    f_act_vis_l, imp_vis_l = [], []

    for r in partidos.itertuples(index=False):
        if temporada_actual is not None and r.SEASON != temporada_actual:
            for k in list(elo.keys()):
                elo[k] = 0.75 * elo[k] + 0.25 * 1500.0
        temporada_actual = r.SEASON

        # Capturar Elo inicial ya ajustado justo antes del primer partido de la temporada actual
        if r.SEASON == TEMPORADAS[-1] and not elo_inicio_temporada:
            elo_inicio_temporada = dict(elo)

        loc, vis, gid, fecha = r.TEAM_ABBREVIATION_LOC, r.TEAM_ABBREVIATION_VIS, r.GAME_ID, r.GAME_DATE

        # 1) Registrar Elo previo al partido
        e_loc, e_vis = elo[loc], elo[vis]
        elo_loc_l.append(e_loc)
        elo_vis_l.append(e_vis)

        # 2) Calcular Fuerza Activa e Impacto de Bajas (siempre >= 0) con estado previo al juego
        def evaluar_plantilla(ab):
            presentes = {pid for pid, _ in jug_por_partido.get((gid, ab), [])}
            candidatos = []
            for pid, eq_act in ultimo_eq_jug.items():
                if eq_act == ab and (fecha - ultima_fecha_jug[pid]).days <= 35 and len(hist_gmsc[pid]) >= 3:
                    candidatos.append((pid, float(np.mean(hist_gmsc[pid]))))
            candidatos.sort(key=lambda x: x[1], reverse=True)
            top9 = candidatos[:9]
            f_hab = sum(v for _, v in top9)
            imp = sum(v for pid, v in top9 if pid not in presentes)
            return f_hab - imp, imp

        fa_loc, ib_loc = evaluar_plantilla(loc)
        fa_vis, ib_vis = evaluar_plantilla(vis)
        f_act_loc_l.append(fa_loc)
        imp_loc_l.append(ib_loc)
        f_act_vis_l.append(fa_vis)
        imp_vis_l.append(ib_vis)

        # 3) Actualizar Elo después del partido (HCA = 55, K = 20)
        esperado_loc = 1.0 / (1.0 + 10.0 ** ((e_vis - (e_loc + 55.0)) / 400.0))
        mov = abs(r.PTS_LOC - r.PTS_VIS)
        mult_mov = np.log(mov + 1.0) * (2.2 / ((e_loc - e_vis) * 0.001 * (1 if r.GANO_LOC else -1) + 2.2))
        delta = 20.0 * max(0.5, min(mult_mov, 2.5)) * (r.GANO_LOC - esperado_loc)
        elo[loc] += delta
        elo[vis] -= delta

        # 4) Actualizar historial de jugadores después del partido
        for ab in (loc, vis):
            for pid, g_val in jug_por_partido.get((gid, ab), []):
                hist_gmsc[pid].append(g_val)
                ultimo_eq_jug[pid] = ab
                ultima_fecha_jug[pid] = fecha

    partidos["ELO_LOC"] = elo_loc_l
    partidos["ELO_VIS"] = elo_vis_l
    partidos["DIF_ELO"] = partidos["ELO_LOC"] - partidos["ELO_VIS"]
    partidos["FUERZA_ACTIVA_LOC"] = f_act_loc_l
    partidos["IMPACTO_BAJAS_LOC"] = imp_loc_l
    partidos["FUERZA_ACTIVA_VIS"] = f_act_vis_l
    partidos["IMPACTO_BAJAS_VIS"] = imp_vis_l

    # Diferenciales clave
    partidos["DIF_NET_RTG_15"] = partidos["NET_RTG_15_LOC"] - partidos["NET_RTG_15_VIS"]
    partidos["DIF_NET_RTG_5"] = partidos["NET_RTG_5_LOC"] - partidos["NET_RTG_5_VIS"]
    partidos["DIF_TS_15"] = partidos["TS_PCT_15_LOC"] - partidos["TS_PCT_15_VIS"]
    partidos["DIF_WIN_15"] = partidos["GANO_15_LOC"] - partidos["GANO_15_VIS"]
    partidos["DIF_SPLIT_NET_10"] = partidos["NET_SPLIT_10_LOC"] - partidos["NET_SPLIT_10_VIS"]
    partidos["DIF_DESCANSO"] = partidos["DIAS_DESCANSO_LOC"] - partidos["DIAS_DESCANSO_VIS"]
    partidos["DIF_FUERZA_ACTIVA"] = partidos["FUERZA_ACTIVA_LOC"] - partidos["FUERZA_ACTIVA_VIS"]
    partidos["DIF_IMPACTO_BAJAS"] = partidos["IMPACTO_BAJAS_VIS"] - partidos["IMPACTO_BAJAS_LOC"]

    return partidos, elo_inicio_temporada


# --- 3. ENTRENAMIENTO, VALIDACIÓN TEMPORAL Y CALIBRACIÓN ---
FEATURES_V4 = [
    "ELO_LOC", "ELO_VIS", "DIF_ELO",
    "OFF_RTG_15_LOC", "DEF_RTG_15_LOC", "OFF_RTG_15_VIS", "DEF_RTG_15_VIS",
    "DIF_NET_RTG_15", "DIF_NET_RTG_5", "DIF_TS_15", "DIF_WIN_15", "DIF_SPLIT_NET_10",
    "DIAS_DESCANSO_LOC", "DIAS_DESCANSO_VIS", "ES_B2B_LOC", "ES_B2B_VIS", "DIF_DESCANSO",
    "FUERZA_ACTIVA_LOC", "FUERZA_ACTIVA_VIS", "DIF_FUERZA_ACTIVA",
    "IMPACTO_BAJAS_LOC", "IMPACTO_BAJAS_VIS", "DIF_IMPACTO_BAJAS",
]


def evaluar_modelo(nombre, modelo, X_test, y_test):
    probs = modelo.predict_proba(X_test)[:, 1]
    acc = ((probs >= 0.5) == y_test).mean()
    ll = log_loss(y_test, probs)
    brier = brier_score_loss(y_test, probs)
    acc_trivial = ((X_test["DIF_NET_RTG_15"].values > 0) == y_test).mean()

    print(f"\n=== {nombre} (Evaluación Out-of-Time: {len(y_test)} partidos) ===")
    print(f"  Local ganó real: {y_test.mean():.1%} | Predicción media modelo: {probs.mean():.1%}")
    print(f"  Accuracy modelo: {acc:.1%} | Regla trivial (NET_RTG_15): {acc_trivial:.1%}")
    print(f"  Log-Loss: {ll:.4f} (azar 0.6931) | Brier Score: {brier:.4f} (azar 0.2500)")

    tabla = pd.DataFrame({
        "p": probs, "y": y_test.values,
        "tramo": pd.cut(probs, [0.0, 0.35, 0.45, 0.55, 0.65, 1.0])
    })
    print("\n  Calibración (prob_media vs gano_local):")
    print(tabla.groupby("tramo", observed=True).agg(
        n=("p", "size"), prob_media=("p", "mean"), gano_local=("y", "mean")
    ).round(3))
    return brier, ll, acc


def main():
    df_eq, df_jug = descargar_temporadas()
    df, elo_inicio_temporada = construir_dataset(df_eq, df_jug)

    # Descartar primeros partidos de cada temporada donde aún no hay historial suficiente
    df_limpio = df.dropna(subset=FEATURES_V4 + ["GANO_LOC"]).copy()
    df_limpio = df_limpio[df_limpio["FUERZA_ACTIVA_LOC"] > 20].reset_index(drop=True)

    # División estrictamente temporal:
    # Entrenamiento = temporadas pasadas | Prueba = temporada 2026-27 completa (out-of-time)
    train = df_limpio[df_limpio["SEASON"] != TEMPORADAS[-1]]
    test = df_limpio[df_limpio["SEASON"] == TEMPORADAS[-1]]

    print(f"\nPartidos entrenamiento ({TEMPORADAS[:-1]}): {len(train)}")
    print(f"Partidos prueba estricta ({TEMPORADAS[-1]}): {len(test)}")

    X_train, y_train = train[FEATURES_V4], train["GANO_LOC"]
    X_test, y_test = test[FEATURES_V4], test["GANO_LOC"]

    tscv = TimeSeriesSplit(n_splits=5)

    # Candidato 1: Regresión Logística L2 (estable y naturalmente calibrada)
    cand_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.08, max_iter=1000))
    ])
    cand_lr.fit(X_train, y_train)
    b_lr, ll_lr, acc_lr = evaluar_modelo("Regresión Logística (L2)", cand_lr, X_test, y_test)

    # Candidato 2: HistGradientBoosting con calibración temporal (Platt/Sigmoide)
    base_hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=3, learning_rate=0.03,
        min_samples_leaf=40, l2_regularization=5.0, random_state=42
    )
    cand_hgb = CalibratedClassifierCV(base_hgb, method="sigmoid", cv=tscv)
    cand_hgb.fit(X_train, y_train)
    b_hgb, ll_hgb, acc_hgb = evaluar_modelo("HistGradientBoosting Calibrado", cand_hgb, X_test, y_test)

    # Elegir el ganador por menor Brier Score en validación temporal
    if b_lr <= b_hgb:
        ganador_nombre, modelo_final = "LogisticRegression_v4", cand_lr
        metricas = {"brier": b_lr, "log_loss": ll_lr, "accuracy": acc_lr}
    else:
        ganador_nombre, modelo_final = "HistGradientBoosting_Calibrado_v4", cand_hgb
        metricas = {"brier": b_hgb, "log_loss": ll_hgb, "accuracy": acc_hgb}

    print(f"\n>>> Ganador por Brier Score: {ganador_nombre} (Brier={metricas['brier']:.4f})")

    # Reentrenar el modelo ganador con TODOS los datos disponibles hasta hoy para producción
    modelo_final.fit(df_limpio[FEATURES_V4], df_limpio["GANO_LOC"])

    paquete = {
        "modelo": modelo_final,
        "tipo": ganador_nombre,
        "version": "v4",
        "features": FEATURES_V4,
        "n_partidos": len(df_limpio),
        "metricas_test": metricas,
        "elo_inicio_temporada": elo_inicio_temporada,
        "stats_entrenamiento": {
            f: {"mean": float(df_limpio[f].mean()), "std": float(df_limpio[f].std())}
            for f in FEATURES_V4
        },
    }
    joblib.dump(paquete, ARCHIVO_SALIDA)
    print(
        f"Modelo guardado exitosamente en {ARCHIVO_SALIDA} "
        f"({len(df_limpio)} partidos | {len(elo_inicio_temporada)} equipos con Elo base)."
    )


if __name__ == "__main__":
    main()