"""Lógica de estadísticas, probabilidad y proyecciones. Sin Streamlit, para poder probarla.

Pensado para modelo_nba_v4.pkl (top-6). El v3 se entrenó con top-9 y ya no recibe las mismas features.
Las features deben calcularse igual que en entrenar_modelo.py: tests/test_nba.py lo verifica.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nba_utils import emparejar_lesionados

# --- Parámetros heurísticos ----------------------------------------------------------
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
    fuerza_hab: pd.Series       # suma del Game Score de los 6 mejores de cada equipo
    stats_jug: pd.DataFrame     # promedios ponderados por jugador (5 y 15 juegos)
    stats_cuartos: dict         # {equipo: {"ANOT": [4], "PERM": [4]}}
    datos_hasta: pd.Timestamp   # fecha del último juego usado
    net_split_loc: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    net_split_vis: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    partidos_elo: pd.DataFrame = field(default_factory=pd.DataFrame)

    def plantilla(self, equipo: str) -> pd.Series:
        """Jugadores del equipo ordenados de mayor a menor Game Score."""
        if equipo not in self.gmsc_jug.index.get_level_values(0):
            return pd.Series(dtype=float)
        return self.gmsc_jug.loc[equipo].sort_values(ascending=False)


def _calcular_elo(partidos_elo: pd.DataFrame, elo_base: dict | None = None) -> dict:
    """Elo dinámico hasta la fecha de corte, partiendo del Elo de inicio de temporada guardado en el .pkl.

    Misma fórmula que entrenar_modelo.py (K=20, ventaja local 55). Con los mismos datos da el mismo
    Elo exacto (test_paridad_entrenamiento_vs_app). Un juego sin MATCHUP queda fuera del Elo.
    """
    elo = defaultdict(lambda: 1500.0)
    if elo_base:
        for eq, val in elo_base.items():
            elo[eq] = float(val)
    if partidos_elo is None or partidos_elo.empty:
        return elo

    for r in partidos_elo.itertuples(index=False):
        loc, vis = r.LOC, r.VIS
        e_loc, e_vis = elo[loc], elo[vis]
        esperado_loc = 1.0 / (1.0 + 10.0 ** ((e_vis - (e_loc + 55.0)) / 400.0))
        mov = abs(r.PTS_LOC - r.PTS_VIS)
        mult_mov = np.log(mov + 1.0) * (2.2 / ((e_loc - e_vis) * 0.001 * (1 if r.GANO_LOC else -1) + 2.2))
        delta = 20.0 * max(0.5, min(mult_mov, 2.5)) * (r.GANO_LOC - esperado_loc)
        elo[loc] += delta
        elo[vis] -= delta
    return elo


def preparar_datos(log_eq: pd.DataFrame, log_jug: pd.DataFrame, fecha_corte=None) -> DatosTemporada:
    """Calcula todas las estadísticas usando SOLO juegos anteriores a `fecha_corte`."""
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
    log_eq["POSESIONES"] = (log_eq["FGA"] + 0.44 * log_eq["FTA"] - log_eq["OREB"] + log_eq["TOV"]).clip(lower=1.0)
    log_eq["OFF_RTG"] = 100 * (log_eq["PTS"] / log_eq["POSESIONES"])
    log_eq["TS_PCT"] = log_eq["PTS"] / (2 * (log_eq["FGA"] + 0.44 * log_eq["FTA"]).clip(lower=1.0))

    cols_q = [c for c in ["Q1", "Q2", "Q3", "Q4"] if c in log_eq.columns]
    for c in cols_q:
        log_eq[c] = pd.to_numeric(log_eq[c], errors="coerce")
    rivales = log_eq[["GAME_ID", "TEAM_ID", "OFF_RTG"] + cols_q].rename(columns={
        "TEAM_ID": "RIVAL_ID", "OFF_RTG": "DEF_RTG",
        "Q1": "Q1_PER", "Q2": "Q2_PER", "Q3": "Q3_PER", "Q4": "Q4_PER"})
    df_eq = pd.merge(log_eq, rivales, on="GAME_ID")
    df_eq = df_eq[df_eq["TEAM_ID"] != df_eq["RIVAL_ID"]].copy()
    df_eq["NET_RTG"] = df_eq["OFF_RTG"] - df_eq["DEF_RTG"]
    df_eq = df_eq.sort_values(["TEAM_ABBREVIATION", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    metricas = ["OFF_RTG", "DEF_RTG", "NET_RTG", "TS_PCT", "REB", "TOV", "PLUS_MINUS", "GANO", "POSESIONES"]
    por_eq = df_eq.groupby("TEAM_ABBREVIATION")
    prom_5 = por_eq.tail(5).groupby("TEAM_ABBREVIATION")[metricas].mean().add_suffix("_5")
    prom_15 = por_eq.tail(15).groupby("TEAM_ABBREVIATION")[metricas].mean().add_suffix("_15")
    stats_eq = pd.concat([prom_5, prom_15], axis=1)
    ultima_fecha = por_eq["GAME_DATE"].max()

    # Splits Local/Visitante (últimos 10 juegos en esa condición) + tabla cronológica para Elo
    if "MATCHUP" in df_eq.columns:
        # Filas sin MATCHUP (NaN): no se sabe si fueron locales. Antes se contaban como visitante
        # (NaN -> "nan" -> ES_LOCAL=0), contaminando los splits y sacando el juego del Elo.
        es_local = df_eq["MATCHUP"].astype(str).str.contains("vs.", regex=False)
        df_eq["ES_LOCAL"] = np.where(df_eq["MATCHUP"].notna(), es_local.astype(int), -1)
        net_split_loc = (
            df_eq[df_eq["ES_LOCAL"] == 1].groupby("TEAM_ABBREVIATION")
            .tail(10).groupby("TEAM_ABBREVIATION")["NET_RTG"].mean()
        )
        net_split_vis = (
            df_eq[df_eq["ES_LOCAL"] == 0].groupby("TEAM_ABBREVIATION")
            .tail(10).groupby("TEAM_ABBREVIATION")["NET_RTG"].mean()
        )
        locs = df_eq[df_eq["ES_LOCAL"] == 1][["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "PTS", "GANO"]].rename(
            columns={"TEAM_ABBREVIATION": "LOC", "PTS": "PTS_LOC", "GANO": "GANO_LOC"}
        )
        viss = df_eq[df_eq["ES_LOCAL"] == 0][["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "PTS"]].rename(
            columns={"TEAM_ABBREVIATION": "VIS", "PTS": "PTS_VIS"}
        )
        partidos_elo = locs.merge(viss, on=["GAME_ID", "GAME_DATE"]).sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    else:
        net_split_loc = stats_eq["NET_RTG_15"]
        net_split_vis = stats_eq["NET_RTG_15"]
        partidos_elo = pd.DataFrame()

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

    datos_hasta = log_eq["GAME_DATE"].max()
    clave = ["TEAM_ABBREVIATION", "PLAYER_NAME"]
    por_jug = log_jug.groupby(clave)

    # Para fuerza habitual, solo considerar el equipo más reciente de cada jugador activo (<= 35 días)
    ult_reg = log_jug.groupby("PLAYER_ID").last().reset_index()
    activos = ult_reg[ult_reg["GAME_DATE"] >= datos_hasta - pd.Timedelta(days=35)]
    pares_activos = set(zip(activos["TEAM_ABBREVIATION"], activos["PLAYER_NAME"]))

    gmsc_todos = por_jug.tail(15).groupby(clave)["GMSC"].mean()
    gmsc_jug = gmsc_todos[gmsc_todos.index.isin(pares_activos)] if pares_activos else gmsc_todos
    fuerza_hab = gmsc_jug.groupby(level=0).agg(lambda s: s.nlargest(6).sum())

    cols_proj = ["PTS", "REB", "AST", "FG3M", "STOCKS", "GMSC"]
    p5 = por_jug.tail(5).groupby(clave)[cols_proj].mean()
    p15 = por_jug.tail(15).groupby(clave)[cols_proj].mean()
    stats_jug = (0.6 * p5 + 0.4 * p15)
    stats_jug["ULTIMO_JUEGO"] = por_jug["GAME_DATE"].max()
    stats_jug = stats_jug.reset_index()

    return DatosTemporada(
        stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, stats_jug, stats_cuartos,
        datos_hasta=datos_hasta,
        net_split_loc=net_split_loc,
        net_split_vis=net_split_vis,
        partidos_elo=partidos_elo,
    )


def calcular_probabilidad(paquete, datos: DatosTemporada, loc, vis, bajas_loc, bajas_vis, fecha_str):
    """Devuelve (prob_local, descanso_local, descanso_visita, marcador)."""
    modelo, features = paquete["modelo"], paquete["features"]
    fecha_dt = pd.to_datetime(fecha_str)

    def perdida(eq, lista):
        """Game Score que pierde el equipo por sus bajas del top-6 + lista de bajas sin ubicar."""
        plantilla = datos.plantilla(eq)
        emparejados = emparejar_lesionados(lista, plantilla.index)
        top6 = plantilla.head(6)
        encontrados = {n for n in emparejados.values() if n and n in top6.index}
        sin_emparejar = [n for n, par in emparejados.items() if par is None]
        return float(top6[list(encontrados)].sum()) if encontrados else 0.0, sin_emparejar
    
    imp_loc, sin_loc = perdida(loc, bajas_loc)
    imp_vis, sin_vis = perdida(vis, bajas_vis)
    fh_loc, fh_vis = float(datos.fuerza_hab.get(loc, 0.0)), float(datos.fuerza_hab.get(vis, 0.0))
    f_loc, f_vis = fh_loc - imp_loc, fh_vis - imp_vis

    s_loc, s_vis = datos.stats_eq.loc[loc], datos.stats_eq.loc[vis]
    desc_loc = max(1, min((fecha_dt - datos.ultima_fecha.loc[loc]).days, 7))
    desc_vis = max(1, min((fecha_dt - datos.ultima_fecha.loc[vis]).days, 7))

    # Features adicionales del Modelo v4 (Elo + splits Local/Visitante + TS%)
    elo = _calcular_elo(datos.partidos_elo, paquete.get("elo_inicio_temporada"))
    elo_loc, elo_vis = float(elo.get(loc, 1500.0)), float(elo.get(vis, 1500.0))
    split_loc = datos.net_split_loc.get(loc, s_loc["NET_RTG_15"])
    split_vis = datos.net_split_vis.get(vis, s_vis["NET_RTG_15"])
    split_loc = float(s_loc["NET_RTG_15"] if pd.isna(split_loc) else split_loc)
    split_vis = float(s_vis["NET_RTG_15"] if pd.isna(split_vis) else split_vis)

    fila = {
        "ELO_LOC": elo_loc, "ELO_VIS": elo_vis, "DIF_ELO": elo_loc - elo_vis,
        "DIAS_DESCANSO_LOC": desc_loc, "ES_B2B_LOC": int(desc_loc == 1),
        "FUERZA_ACTIVA_LOC": f_loc, "IMPACTO_BAJAS_LOC": imp_loc,
        "DIAS_DESCANSO_VIS": desc_vis, "ES_B2B_VIS": int(desc_vis == 1),
        "FUERZA_ACTIVA_VIS": f_vis, "IMPACTO_BAJAS_VIS": imp_vis,
        **{f"{k}_LOC": v for k, v in s_loc.items() if k not in ["POSESIONES_5", "POSESIONES_15"]},
        **{f"{k}_VIS": v for k, v in s_vis.items() if k not in ["POSESIONES_5", "POSESIONES_15"]},
        "DIF_NET_RTG_15": s_loc["NET_RTG_15"] - s_vis["NET_RTG_15"],
        "DIF_NET_RTG_5": s_loc["NET_RTG_5"] - s_vis["NET_RTG_5"],
        "DIF_TS_15": s_loc["TS_PCT_15"] - s_vis["TS_PCT_15"],
        "DIF_WIN_15": s_loc["GANO_15"] - s_vis["GANO_15"],
        "DIF_SPLIT_NET_10": split_loc - split_vis,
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