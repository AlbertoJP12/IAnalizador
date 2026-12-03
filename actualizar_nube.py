"""Descarga desde ESPN los juegos terminados y actualiza cache_equipos.csv y cache_jugadores.csv.

Pensado para correr a diario en GitHub Actions (ver .github/workflows/actualizar_datos.yml),
pero también funciona en local:  python actualizar_nube.py
"""
import sys
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from nba_utils import (TEAM_IDS, URL_ESPN, get_json, limpiar_equipos, limpiar_jugadores,
                       norm_abrev)

RUTA_EQ, RUTA_JUG = "cache_equipos.csv", "cache_jugadores.csv"
DIAS_REVISION = 3        # cada corrida revisa los últimos 3 días: un partido que falló ayer se recupera hoy
DIAS_BACKFILL_Q = 30     # fechas recientes a las que se les rellenan los puntos por cuarto
PAUSA = 0.25             # segundos entre llamadas, para ser amable con ESPN
COLS_Q = ["Q1", "Q2", "Q3", "Q4"]

_scoreboards = {}


def a_int(valor, defecto=0) -> int:
    try:
        return int(float(valor))
    except (TypeError, ValueError):
        return defecto


def parse_split(val):
    """'7-15' -> (7, 15)"""
    try:
        a, b = str(val).split("-")
        return int(a), int(b)
    except Exception:
        return 0, 0


def parse_minutos(valor) -> float:
    """'31' -> 31.0 ; '31:25' -> 31.42"""
    texto = str(valor)
    if ":" in texto:
        m, s = texto.split(":")[:2]
        return a_int(m) + a_int(s) / 60
    return float(a_int(texto))


def scoreboard(fecha_iso: str) -> dict:
    """Marcador de ESPN para un día (una sola llamada por fecha, con memoria)."""
    if fecha_iso not in _scoreboards:
        _scoreboards[fecha_iso] = get_json(
            f"{URL_ESPN}/scoreboard?dates={fecha_iso.replace('-', '')}")
    return _scoreboards[fecha_iso]


def juego_terminado(ev: dict) -> bool:
    comp = ev.get("competitions", [{}])[0]
    return bool(comp.get("status", {}).get("type", {}).get("completed", False))


def cuartos_de(fecha_iso: str) -> dict:
    """{(fecha, EQUIPO): (Q1, Q2, Q3, Q4)} de los juegos terminados ese día."""
    mapa = {}
    for ev in scoreboard(fecha_iso).get("events", []):
        if not juego_terminado(ev):
            continue
        for c in ev["competitions"][0].get("competitors", []):
            ls = c.get("linescores", [])
            if len(ls) >= 4:
                mapa[(fecha_iso, norm_abrev(c["team"]["abbreviation"]))] = tuple(a_int(ls[i]["value"]) for i in range(4))
    return mapa


def matchups_de(fecha_iso: str) -> dict:
    """{(fecha, EQUIPO): 'EQ vs. RIVAL' (local) | 'EQ @ RIVAL' (visitante)} de los juegos terminados ese día."""
    mapa = {}
    for ev in scoreboard(fecha_iso).get("events", []):
        if not juego_terminado(ev):
            continue
        comps = ev["competitions"][0].get("competitors", [])
        if len(comps) != 2:
            continue
        abrevs = [norm_abrev(c["team"]["abbreviation"]) for c in comps]
        for i, c in enumerate(comps):
            propio, rival = abrevs[i], abrevs[1 - i]
            mapa[(fecha_iso, propio)] = f"{propio} vs. {rival}" if c.get("homeAway") == "home" else f"{propio} @ {rival}"
    return mapa


def procesar_juego(ev: dict, fecha_iso: str):
    """Convierte un juego de ESPN en filas de equipos y jugadores. Lanza ValueError si está incompleto."""
    comp = ev["competitions"][0]
    game_id = str(ev["id"])
    competidores = comp.get("competitors", [])
    if len(competidores) != 2:
        raise ValueError("el juego no tiene 2 equipos")

    marcador, es_local = {}, {}
    for c in competidores:
        ab = norm_abrev(c["team"]["abbreviation"])
        es_local[ab] = c.get("homeAway") == "home"
        ls = c.get("linescores", [])
        marcador[ab] = {
            "PTS": a_int(c.get("score")), "WL": "W" if c.get("winner") else "L",
            **{q: (a_int(ls[i]["value"]) if len(ls) > i else np.nan) for i, q in enumerate(COLS_Q)},
        }
    (e1, m1), (e2, m2) = marcador.items()
    if m1["PTS"] <= 0 or m2["PTS"] <= 0:
        raise ValueError("marcador en 0")
    m1["PLUS_MINUS"], m2["PLUS_MINUS"] = m1["PTS"] - m2["PTS"], m2["PTS"] - m1["PTS"]

    box = get_json(f"{URL_ESPN}/summary?event={game_id}").get("boxscore", {})
    filas_eq, filas_jug = [], []

    for t in box.get("teams", []):
        ab = norm_abrev(t["team"]["abbreviation"])
        if ab not in marcador:
            continue
        stats = {s["name"]: s["displayValue"] for s in t.get("statistics", [])}
        _, fga = parse_split(stats.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
        _, fta = parse_split(stats.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
        filas_eq.append({
            "GAME_ID": game_id, "TEAM_ID": TEAM_IDS.get(ab, a_int(t["team"].get("id"))),
            "TEAM_ABBREVIATION": ab, "GAME_DATE": fecha_iso, **marcador[ab],
            "FGA": fga, "FTA": fta, "OREB": a_int(stats.get("offensiveRebounds")),
            "REB": a_int(stats.get("totalRebounds")), "TOV": a_int(stats.get("turnovers")),
        })
    if len(filas_eq) != 2:
        raise ValueError("boxscore de equipos incompleto")
    for fila in filas_eq:  # sin MATCHUP se pierde quién fue local, y eso hace falta para evaluar el modelo
        rival = next(f["TEAM_ABBREVIATION"] for f in filas_eq if f is not fila)
        fila["MATCHUP"] = (f"{fila['TEAM_ABBREVIATION']} vs. {rival}" if es_local[fila["TEAM_ABBREVIATION"]]
                           else f"{fila['TEAM_ABBREVIATION']} @ {rival}")

    for p_team in box.get("players", []):
        ab = norm_abrev(p_team["team"]["abbreviation"])
        bloque = (p_team.get("statistics") or [{}])[0]
        cols = bloque.get("names", [])
        if not cols:
            continue
        for ath in bloque.get("athletes", []):
            if ath.get("didNotPlay", False) or not ath.get("stats"):
                continue
            v = dict(zip(cols, ath["stats"]))
            fgm, fga = parse_split(v.get("FG", "0-0"))
            fg3m, fg3a = parse_split(v.get("3PT", "0-0"))
            ftm, fta = parse_split(v.get("FT", "0-0"))
            filas_jug.append({
                "GAME_ID": game_id, "PLAYER_ID": a_int(ath["athlete"]["id"]),
                "PLAYER_NAME": ath["athlete"]["displayName"], "TEAM_ID": TEAM_IDS.get(ab),
                "TEAM_ABBREVIATION": ab, "GAME_DATE": fecha_iso, "MIN": parse_minutos(v.get("MIN", "0")),
                "PTS": a_int(v.get("PTS")), "FGM": fgm, "FGA": fga, "FG3M": fg3m, "FG3A": fg3a,
                "FTM": ftm, "FTA": fta, "OREB": a_int(v.get("OREB")), "DREB": a_int(v.get("DREB")),
                "REB": a_int(v.get("REB")), "STL": a_int(v.get("STL")), "AST": a_int(v.get("AST")),
                "BLK": a_int(v.get("BLK")), "PF": a_int(v.get("PF")), "TOV": a_int(v.get("TO")),
            })
    if not filas_jug:
        raise ValueError("boxscore de jugadores vacío")
    return filas_eq, filas_jug


def rellenar_faltantes(df_eq: pd.DataFrame) -> pd.DataFrame:
    """Completa Q1-Q4 y MATCHUP (quién fue local) en filas que no los tienen.

    Sin MATCHUP el juego queda fuera del Elo y de los splits local/visitante del modelo v4.
    """
    if "MATCHUP" not in df_eq.columns:
        df_eq["MATCHUP"] = np.nan
    faltan = df_eq[df_eq["Q1"].isna() | df_eq["MATCHUP"].isna()]
    if faltan.empty:
        return df_eq
    fechas = sorted(faltan["GAME_DATE"].unique())[-DIAS_BACKFILL_Q:]
    cuartos, matchups = {}, {}
    for f in fechas:
        try:
            cuartos.update(cuartos_de(f))
            matchups.update(matchups_de(f))
        except Exception as e:
            print(f"  aviso: no se pudo leer el marcador de {f}: {e}")
        time.sleep(PAUSA / 2)
    for idx, r in faltan.iterrows():
        clave = (r["GAME_DATE"], r["TEAM_ABBREVIATION"])
        if pd.isna(r["Q1"]) and clave in cuartos:
            df_eq.loc[idx, COLS_Q] = cuartos[clave]
        if pd.isna(r["MATCHUP"]) and clave in matchups:
            df_eq.loc[idx, "MATCHUP"] = matchups[clave]
    return df_eq


def main() -> int:
    # limpiar_* también repara cualquier mezcla previa de IDs/nombres entre NBA.com y ESPN
    df_eq = limpiar_equipos(pd.read_csv(RUTA_EQ, float_precision="round_trip"))
    df_jug = limpiar_jugadores(pd.read_csv(RUTA_JUG, float_precision="round_trip"))  # round_trip: evita diffs de ruido decimal en git
    for q in COLS_Q:
        if q not in df_eq.columns:
            df_eq[q] = np.nan

    # Clave de juego = (fecha, equipo). Antes era GAME_ID, pero NBA.com y ESPN usan IDs distintos
    # para el mismo partido y se duplicaban los juegos del día en que cambiaba la fuente.
    conocidos = set(zip(df_eq["GAME_DATE"], df_eq["TEAM_ABBREVIATION"]))
    ultima = pd.to_datetime(df_eq["GAME_DATE"]).max().date()
    hoy = datetime.now(timezone.utc).date()
    cursor = ultima - timedelta(days=DIAS_REVISION - 1)

    nuevos_eq, nuevos_jug, errores = [], [], []
    while cursor <= hoy:
        fecha_iso = cursor.isoformat()
        try:
            eventos = scoreboard(fecha_iso).get("events", [])
        except Exception as e:
            errores.append(f"{fecha_iso}: {e}")
            cursor += timedelta(days=1)
            continue
        for ev in eventos:
            if not juego_terminado(ev):
                continue
            abrevs = [norm_abrev(c["team"]["abbreviation"]) for c in ev["competitions"][0].get("competitors", [])]
            if abrevs and all((fecha_iso, ab) in conocidos for ab in abrevs):
                continue  # ya lo tenemos: no vale la pena gastar otra llamada
            try:
                filas_eq, filas_jug = procesar_juego(ev, fecha_iso)
            except Exception as e:  # un partido malo no debe tumbar toda la corrida
                errores.append(f"{fecha_iso} juego {ev.get('id')}: {e}")
                continue
            nuevos_eq += filas_eq
            nuevos_jug += filas_jug
            conocidos.update((fecha_iso, ab) for ab in abrevs)
            time.sleep(PAUSA)
        cursor += timedelta(days=1)

    if nuevos_eq:
        df_eq = pd.concat([df_eq, pd.DataFrame(nuevos_eq)], ignore_index=True)
        df_jug = pd.concat([df_jug, pd.DataFrame(nuevos_jug)], ignore_index=True)
    df_eq = rellenar_faltantes(limpiar_equipos(df_eq))
    df_jug = limpiar_jugadores(df_jug)

    df_eq.to_csv(RUTA_EQ, index=False)
    df_jug.to_csv(RUTA_JUG, index=False)

    print(f"Juegos nuevos: {len(nuevos_eq) // 2} | filas de jugadores nuevas: {len(nuevos_jug)} "
          f"| último juego en el CSV: {df_eq['GAME_DATE'].max()}")
    for e in errores:
        print(f"ERROR: {e}", file=sys.stderr)
    return 1 if errores else 0   # código 1 => el workflow se marca en rojo y GitHub te avisa


if __name__ == "__main__":
    sys.exit(main())
