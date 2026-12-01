"""Lógica de estadísticas, probabilidad y proyecciones. Sin Streamlit, para poder probarla.

IMPORTANTE: las features de `calcular_probabilidad` deben seguir calculándose igual que
cuando se entrenó modelo_nba_v3.pkl. Aquí solo se corrigieron errores de datos (orden de
juegos, nombres de jugadores, fuga de información); las definiciones no cambian.
"""
from dataclasses import dataclass

import pandas as pd

from nba_utils import emparejar_lesionados

# --- Parámetros heurísticos (antes eran números sueltos dentro de las funciones) ---------
PESO_CUARTOS_BASE = [0.256, 0.252, 0.248, 0.244]   # reparto de puntos si no hay linescores
PESO_ATAQUE, PESO_DEFENSA_RIVAL = 0.55, 0.45        # mezcla ataque propio / defensa rival
TOPE_RATIO_BAJAS = 0.45                             # máx. proporción de fuerza perdida
SENSIBILIDAD_BAJAS = 0.32                           # cuánto penaliza esa pérdida los puntos
BONO_LOCAL, PENAL_VISITA = 1.012, 0.988
DIAS_MAX_INACTIVO = 30                              # jugadores sin jugar > 30 días no se proyectan


@dataclass
class DatosTemporada:
    stats_eq: pd.DataFrame      # promedios 5 y 15 juegos por equipo
    ultima_fecha: pd.Series     # último juego de cada equipo (antes de la fecha de corte)
    gmsc_jug: pd.Series         # Game Score (15 juegos) indexado por (equipo, jugador)
    fuerza_hab: pd.Series       # suma del Game Score de los 9 mejores de cada equipo
    stats_jug: pd.DataFrame     # promedios ponderados por jugador (5 y 15 juegos)
    stats_cuartos: dict         # {equipo: {"ANOT": [4], "PERM": [4]}}
    datos_hasta: pd.Timestamp   # fecha del último juego usado

    def plantilla(self, equipo: str) -> pd.Series:
        """Jugadores del equipo ordenados de mayor a menor Game Score."""
        if equipo not in self.gmsc_jug.index.get_level_values(0):
            return pd.Series(dtype=float)
        return self.gmsc_jug.loc[equipo].sort_values(ascending=False)


def preparar_datos(log_eq: pd.DataFrame, log_jug: pd.DataFrame, fecha_corte=None) -> DatosTemporada:
    """Calcula todas las estadísticas usando SOLO juegos anteriores a `fecha_corte`.

    Sin fecha de corte, al analizar un día cuyos partidos ya se jugaron el modelo "veía"
    el resultado (fuga de información) y los descansos salían en 0 días.
    """
    log_eq, log_jug = log_eq.copy(), log_jug.copy()
    log_eq["GAME_DATE"] = pd.to_datetime(log_eq["GAME_DATE"], format="mixed")
    log_jug["GAME_DATE"] = pd.to_datetime(log_jug["GAME_DATE"], format="mixed")
    if fecha_corte is not None:
        corte = pd.Timestamp(fecha_corte)
        log_eq = log_eq[log_eq["GAME_DATE"] < corte]
        log_jug = log_jug[log_jug["GAME_DATE"] < corte]
    if log_eq.empty:
        raise ValueError("No hay juegos registrados antes de la fecha seleccionada.")

    # --- Equipos ---------------------------------------------------------------------
    log_eq["GANO"] = (log_eq["WL"] == "W").astype(int)
    log_eq["POSESIONES"] = log_eq["FGA"] + 0.44 * log_eq["FTA"] - log_eq["OREB"] + log_eq["TOV"]
    log_eq["OFF_RTG"] = 100 * (log_eq["PTS"] / log_eq["POSESIONES"])
    log_eq["TS_PCT"] = log_eq["PTS"] / (2 * (log_eq["FGA"] + 0.44 * log_eq["FTA"]))

    cols_q = [c for c in ["Q1", "Q2", "Q3", "Q4"] if c in log_eq.columns]
    for c in cols_q:
        log_eq[c] = pd.to_numeric(log_eq[c], errors="coerce")
    rivales = log_eq[["GAME_ID", "TEAM_ID", "OFF_RTG"] + cols_q].rename(columns={
        "TEAM_ID": "RIVAL_ID", "OFF_RTG": "DEF_RTG",
        "Q1": "Q1_PER", "Q2": "Q2_PER", "Q3": "Q3_PER", "Q4": "Q4_PER"})
    df_eq = pd.merge(log_eq, rivales, on="GAME_ID")
    df_eq = df_eq[df_eq["TEAM_ID"] != df_eq["RIVAL_ID"]].copy()
    df_eq["NET_RTG"] = df_eq["OFF_RTG"] - df_eq["DEF_RTG"]
    # Antes se ordenaba por TEAM_ID: con IDs de NBA y de ESPN mezclados, "los últimos 5
    # juegos" de 26 de 30 equipos NO eran los más recientes. Se ordena por equipo y fecha.
    df_eq = df_eq.sort_values(["TEAM_ABBREVIATION", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    metricas = ["OFF_RTG", "DEF_RTG", "NET_RTG", "TS_PCT", "REB", "TOV", "PLUS_MINUS", "GANO", "POSESIONES"]
    por_eq = df_eq.groupby("TEAM_ABBREVIATION")
    prom_5 = por_eq.tail(5).groupby("TEAM_ABBREVIATION")[metricas].mean().add_suffix("_5")
    prom_15 = por_eq.tail(15).groupby("TEAM_ABBREVIATION")[metricas].mean().add_suffix("_15")
    stats_eq = pd.concat([prom_5, prom_15], axis=1)
    ultima_fecha = por_eq["GAME_DATE"].max()

    # Promedios reales por cuarto (últimos 12 juegos con linescores); si no hay, reparto fijo
    stats_cuartos = {}
    tiene_q = all(c in df_eq.columns for c in ["Q1", "Q2", "Q3", "Q4", "Q1_PER", "Q2_PER", "Q3_PER", "Q4_PER"])
    for eq, grp in df_eq.groupby("TEAM_ABBREVIATION"):
        if tiene_q:
            val = grp.dropna(subset=["Q1", "Q2", "Q3", "Q4", "Q1_PER", "Q2_PER", "Q3_PER", "Q4_PER"]).tail(12)
            if len(val) >= 3:
                stats_cuartos[eq] = {
                    "ANOT": [val[f"Q{i}"].mean() for i in range(1, 5)],
                    "PERM": [val[f"Q{i}_PER"].mean() for i in range(1, 5)],
                }
                continue
        pts_base = stats_eq.loc[eq, "OFF_RTG_15"] * (stats_eq.loc[eq, "POSESIONES_15"] / 100.0)
        def_base = stats_eq.loc[eq, "DEF_RTG_15"] * (stats_eq.loc[eq, "POSESIONES_15"] / 100.0)
        stats_cuartos[eq] = {"ANOT": [pts_base * w for w in PESO_CUARTOS_BASE],
                             "PERM": [def_base * w for w in PESO_CUARTOS_BASE]}

    # --- Jugadores -------------------------------------------------------------------
    log_jug = log_jug.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
    if "REB" not in log_jug.columns:
        log_jug["REB"] = log_jug["OREB"] + log_jug["DREB"]
    for col in ["FG3M", "STL", "BLK"]:
        if col not in log_jug.columns:
            log_jug[col] = 0.0

    log_jug["STOCKS"] = log_jug["STL"] + log_jug["BLK"]
    log_jug["GMSC"] = (
        log_jug["PTS"] + 0.4 * log_jug["FGM"] - 0.7 * log_jug["FGA"]
        - 0.4 * (log_jug["FTA"] - log_jug["FTM"]) + 0.7 * log_jug["OREB"]
        + 0.3 * log_jug["DREB"] + log_jug["STL"] + 0.7 * log_jug["AST"]
        + 0.7 * log_jug["BLK"] - 0.4 * log_jug["PF"] - log_jug["TOV"]
    )
    clave = ["TEAM_ABBREVIATION", "PLAYER_NAME"]
    por_jug = log_jug.groupby(clave)
    gmsc_jug = por_jug.tail(15).groupby(clave)["GMSC"].mean()
    fuerza_hab = gmsc_jug.groupby(level=0).agg(lambda s: s.nlargest(9).sum())

    cols_proj = ["PTS", "REB", "AST", "FG3M", "STOCKS", "GMSC"]
    p5 = por_jug.tail(5).groupby(clave)[cols_proj].mean()
    p15 = por_jug.tail(15).groupby(clave)[cols_proj].mean()
    stats_jug = (0.6 * p5 + 0.4 * p15)
    stats_jug["ULTIMO_JUEGO"] = por_jug["GAME_DATE"].max()
    stats_jug = stats_jug.reset_index()

    return DatosTemporada(stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, stats_jug, stats_cuartos,
                          datos_hasta=log_eq["GAME_DATE"].max())


def calcular_probabilidad(paquete, datos: DatosTemporada, loc, vis, bajas_loc, bajas_vis, fecha_str):
    """Devuelve (prob_local, descanso_local, descanso_visita, marcador)."""
    modelo, features = paquete["modelo"], paquete["features"]
    fecha_dt = pd.to_datetime(fecha_str)

    def perdida(eq, lista):
        """Game Score que pierde el equipo por sus bajas + lista de bajas que no se pudieron ubicar."""
        plantilla = datos.plantilla(eq)
        emparejados = emparejar_lesionados(lista, plantilla.index)
        encontrados = {n for n in emparejados.values() if n}
        sin_emparejar = [n for n, par in emparejados.items() if par is None]
        return float(plantilla[list(encontrados)].sum()) if encontrados else 0.0, sin_emparejar

    imp_loc, sin_loc = perdida(loc, bajas_loc)
    imp_vis, sin_vis = perdida(vis, bajas_vis)
    fh_loc, fh_vis = float(datos.fuerza_hab.get(loc, 0.0)), float(datos.fuerza_hab.get(vis, 0.0))
    f_loc, f_vis = fh_loc - imp_loc, fh_vis - imp_vis

    s_loc, s_vis = datos.stats_eq.loc[loc], datos.stats_eq.loc[vis]
    desc_loc = min((fecha_dt - datos.ultima_fecha.loc[loc]).days, 7)
    desc_vis = min((fecha_dt - datos.ultima_fecha.loc[vis]).days, 7)

    fila = {
        "DIAS_DESCANSO_LOC": desc_loc, "ES_B2B_LOC": int(desc_loc == 1),
        "FUERZA_ACTIVA_LOC": f_loc, "IMPACTO_BAJAS_LOC": imp_loc,
        "DIAS_DESCANSO_VIS": desc_vis, "ES_B2B_VIS": int(desc_vis == 1),
        "FUERZA_ACTIVA_VIS": f_vis, "IMPACTO_BAJAS_VIS": imp_vis,
        **{f"{k}_LOC": v for k, v in s_loc.items() if k not in ["POSESIONES_5", "POSESIONES_15"]},
        **{f"{k}_VIS": v for k, v in s_vis.items() if k not in ["POSESIONES_5", "POSESIONES_15"]},
        "DIF_NET_RTG_15": s_loc["NET_RTG_15"] - s_vis["NET_RTG_15"],
        "DIF_NET_RTG_5": s_loc["NET_RTG_5"] - s_vis["NET_RTG_5"],
        "DIF_WIN_15": s_loc["GANO_15"] - s_vis["GANO_15"],
        "DIF_DESCANSO": desc_loc - desc_vis,
        "DIF_FUERZA_ACTIVA": f_loc - f_vis,
        "DIF_IMPACTO_BAJAS": imp_vis - imp_loc,
    }
    faltan = [f for f in features if f not in fila]
    if faltan:
        raise KeyError(f"El modelo espera features que no se calculan: {faltan}")
    prob_loc = float(modelo.predict_proba(pd.DataFrame([fila])[features])[0][1])

    # Impacto de lesiones en anotación y ritmo
    ratio_loc = min(imp_loc / max(fh_loc, 1.0), TOPE_RATIO_BAJAS)
    ratio_vis = min(imp_vis / max(fh_vis, 1.0), TOPE_RATIO_BAJAS)
    penal_loc = (1.0 - ratio_loc * SENSIBILIDAD_BAJAS) * BONO_LOCAL
    penal_vis = (1.0 - ratio_vis * SENSIBILIDAD_BAJAS) * PENAL_VISITA

    # Cruce cuarto por cuarto: lo que anota el ataque mezclado con lo que permite el rival
    qs_loc, qs_vis = datos.stats_cuartos[loc], datos.stats_cuartos[vis]
    q_loc = [round((qs_loc["ANOT"][i] * PESO_ATAQUE + qs_vis["PERM"][i] * PESO_DEFENSA_RIVAL) * penal_loc, 1) for i in range(4)]
    q_vis = [round((qs_vis["ANOT"][i] * PESO_ATAQUE + qs_loc["PERM"][i] * PESO_DEFENSA_RIVAL) * penal_vis, 1) for i in range(4)]

    marcador = {
        "PTS_LOC": round(sum(q_loc), 1), "PTS_VIS": round(sum(q_vis), 1),
        "TOTAL": round(sum(q_loc) + sum(q_vis), 1),
        "1H_TOT": round(q_loc[0] + q_loc[1] + q_vis[0] + q_vis[1], 1),
        "Q_LOC": q_loc, "Q_VIS": q_vis,
        "BAJAS_SIN_EMPAREJAR": sin_loc + sin_vis,
    }
    return prob_loc, desc_loc, desc_vis, marcador


def proyectar_jugadores_partido(datos: DatosTemporada, eq, rival, bajas_eq, es_local: bool, fecha_corte=None):
    plantilla = datos.stats_jug[datos.stats_jug["TEAM_ABBREVIATION"] == eq].copy()
    # Quien lleva semanas sin jugar (traspasado, cortado, lesión larga) ya no cuenta en la proyección
    referencia = pd.Timestamp(fecha_corte) if fecha_corte is not None else datos.datos_hasta
    plantilla = plantilla[plantilla["ULTIMO_JUEGO"] >= referencia - pd.Timedelta(days=DIAS_MAX_INACTIVO)]
    if plantilla.empty:
        return pd.DataFrame()

    lesionados = {n for n in emparejar_lesionados(bajas_eq, plantilla["PLAYER_NAME"]).values() if n}
    es_baja = plantilla["PLAYER_NAME"].isin(lesionados)
    gmsc_perdido = plantilla.loc[es_baja, "GMSC"].sum()
    plantilla = plantilla[~es_baja].copy()

    def_liga = datos.stats_eq["DEF_RTG_15"].mean()
    factor_rival = datos.stats_eq.loc[rival, "DEF_RTG_15"] / def_liga
    factor_local = 1.015 if es_local else 0.985
    f_hab = float(datos.fuerza_hab.get(eq, 100.0))
    uso = gmsc_perdido / max(f_hab, 1.0)
    factor_uso = 1.0 + min(uso * 0.25, 0.10)

    mult_ofensivo = factor_rival * factor_local * factor_uso
    mult_rebotes = (1.0 + (factor_rival - 1.0) * 0.4) * (1.0 + min(uso * 0.15, 0.06))

    plantilla["PTS_PROY"] = (plantilla["PTS"] * mult_ofensivo).round(1)
    plantilla["REB_PROY"] = (plantilla["REB"] * mult_rebotes).round(1)
    plantilla["AST_PROY"] = (plantilla["AST"] * mult_ofensivo).round(1)
    plantilla["PRA_PROY"] = (plantilla["PTS_PROY"] + plantilla["REB_PROY"] + plantilla["AST_PROY"]).round(1)
    plantilla["3PM_PROY"] = (plantilla["FG3M"] * mult_ofensivo).round(1)
    plantilla["STK_PROY"] = (plantilla["STOCKS"] * factor_local).round(1)

    return plantilla.sort_values("GMSC", ascending=False).head(8)[
        ["PLAYER_NAME", "PTS_PROY", "REB_PROY", "AST_PROY", "PRA_PROY", "3PM_PROY", "STK_PROY"]
    ]
