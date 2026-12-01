import time
import requests
import pandas as pd
from datetime import datetime, timedelta

MAPA_ESPN = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}

def norm_abrev(abrev: str) -> str:
    return MAPA_ESPN.get(abrev, abrev)

def parse_split(val: str):
    try:
        a, b = str(val).split("-")
        return int(a), int(b)
    except Exception:
        return 0, 0

def obtener_cuartos_fecha(fecha_dt: datetime) -> dict:
    """Devuelve {(FECHA, TEAM_ABBR): (Q1, Q2, Q3, Q4)} desde el marcador de ESPN."""
    fecha_str = fecha_dt.strftime("%Y%m%d")
    fecha_iso = fecha_dt.strftime("%Y-%m-%d")
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={fecha_str}"
    sb = requests.get(url, timeout=15).json()
    mapa_q = {}
    for ev in sb.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        if not comp.get("status", {}).get("type", {}).get("completed", False):
            continue
        for c in comp.get("competitors", []):
            ab = norm_abrev(c["team"]["abbreviation"])
            ls = c.get("linescores", [])
            if len(ls) >= 4:
                mapa_q[(fecha_iso, ab)] = (
                    int(float(ls[0]["value"])),
                    int(float(ls[1]["value"])),
                    int(float(ls[2]["value"])),
                    int(float(ls[3]["value"])),
                )
    return mapa_q

def descargar_partidos_espn_fecha(fecha_dt: datetime):
    fecha_str = fecha_dt.strftime("%Y%m%d")
    fecha_iso = fecha_dt.strftime("%Y-%m-%d")
    url_sb = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={fecha_str}"
    sb = requests.get(url_sb, timeout=15).json()

    nuevos_eq, nuevos_jug = [], []

    for ev in sb.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        if not comp.get("status", {}).get("type", {}).get("completed", False):
            continue

        game_id = str(ev["id"])
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue

        info_marcador = {}
        for c in competitors:
            ab = norm_abrev(c["team"]["abbreviation"])
            ls = c.get("linescores", [])
            q_vals = [int(float(ls[i]["value"])) if len(ls) > i else None for i in range(4)]
            info_marcador[ab] = {
                "TEAM_ID": int(c["team"]["id"]),
                "PTS": int(c.get("score", 0)),
                "WL": "W" if c.get("winner") else "L",
                "Q1": q_vals[0], "Q2": q_vals[1], "Q3": q_vals[2], "Q4": q_vals[3],
            }

        equipos_ab = list(info_marcador.keys())
        if len(equipos_ab) == 2:
            e1, e2 = equipos_ab[0], equipos_ab[1]
            info_marcador[e1]["PLUS_MINUS"] = info_marcador[e1]["PTS"] - info_marcador[e2]["PTS"]
            info_marcador[e2]["PLUS_MINUS"] = info_marcador[e2]["PTS"] - info_marcador[e1]["PTS"]

        url_sum = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={game_id}"
        summary = requests.get(url_sum, timeout=15).json()
        box = summary.get("boxscore", {})

        for t in box.get("teams", []):
            ab = norm_abrev(t["team"]["abbreviation"])
            if ab not in info_marcador:
                continue
            stats_dict = {s["name"]: s["displayValue"] for s in t.get("statistics", [])}
            _, fga = parse_split(stats_dict.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
            _, fta = parse_split(stats_dict.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
            oreb = int(float(stats_dict.get("offensiveRebounds", 0)))
            reb = int(float(stats_dict.get("totalRebounds", 0)))
            tov = int(float(stats_dict.get("turnovers", 0)))

            nuevos_eq.append({
                "GAME_ID": game_id, "TEAM_ID": info_marcador[ab]["TEAM_ID"],
                "TEAM_ABBREVIATION": ab, "GAME_DATE": fecha_iso,
                "WL": info_marcador[ab]["WL"], "PTS": info_marcador[ab]["PTS"],
                "Q1": info_marcador[ab]["Q1"], "Q2": info_marcador[ab]["Q2"],
                "Q3": info_marcador[ab]["Q3"], "Q4": info_marcador[ab]["Q4"],
                "FGA": fga, "FTA": fta, "OREB": oreb, "REB": reb, "TOV": tov,
                "PLUS_MINUS": info_marcador[ab]["PLUS_MINUS"],
            })

        for p_team in box.get("players", []):
            ab = norm_abrev(p_team["team"]["abbreviation"])
            stat_block = p_team.get("statistics", [{}])[0]
            cols = stat_block.get("names", [])
            if not cols:
                continue

            for ath in stat_block.get("athletes", []):
                if ath.get("didNotPlay", False) or not ath.get("stats"):
                    continue
                vals = dict(zip(cols, ath["stats"]))
                fgm, fga = parse_split(vals.get("FG", "0-0"))
                fg3m, fg3a = parse_split(vals.get("3PT", "0-0"))
                ftm, fta = parse_split(vals.get("FT", "0-0"))
                min_str = str(vals.get("MIN", "0")).split(":")[0]

                nuevos_jug.append({
                    "GAME_ID": game_id,
                    "PLAYER_ID": int(ath["athlete"]["id"]),
                    "PLAYER_NAME": ath["athlete"]["displayName"],
                    "TEAM_ABBREVIATION": ab,
                    "GAME_DATE": fecha_iso,
                    "MIN": float(min_str) if min_str.isdigit() else 0.0,
                    "PTS": int(float(vals.get("PTS", 0))),
                    "FGM": fgm, "FGA": fga,
                    "FG3M": fg3m, "FG3A": fg3a,
                    "FTM": ftm, "FTA": fta,
                    "OREB": int(float(vals.get("OREB", 0))),
                    "DREB": int(float(vals.get("DREB", 0))),
                    "REB": int(float(vals.get("REB", 0))),
                    "STL": int(float(vals.get("STL", 0))),
                    "AST": int(float(vals.get("AST", 0))),
                    "BLK": int(float(vals.get("BLK", 0))),
                    "PF": int(float(vals.get("PF", 0))),
                    "TOV": int(float(vals.get("TO", 0))),
                })

        time.sleep(0.25)

    return nuevos_eq, nuevos_jug

def main():
    df_eq = pd.read_csv("cache_equipos.csv")
    df_jug = pd.read_csv("cache_jugadores.csv")

    for col in ["Q1", "Q2", "Q3", "Q4"]:
        if col not in df_eq.columns:
            df_eq[col] = None
    if "MIN" not in df_jug.columns:
        df_jug["MIN"] = None

    df_eq["GAME_ID"] = df_eq["GAME_ID"].astype(str)
    df_jug["GAME_ID"] = df_jug["GAME_ID"].astype(str)
    df_eq["GAME_DATE"] = pd.to_datetime(df_eq["GAME_DATE"], format="mixed").dt.strftime("%Y-%m-%d")
    df_jug["GAME_DATE"] = pd.to_datetime(df_jug["GAME_DATE"], format="mixed").dt.strftime("%Y-%m-%d")

    ultima_fecha = pd.to_datetime(df_eq["GAME_DATE"]).max().date()
    hoy = datetime.utcnow().date()

    fecha_cursor = ultima_fecha
    todos_eq, todos_jug = [], []

    while fecha_cursor <= hoy:
        eq_dia, jug_dia = descargar_partidos_espn_fecha(datetime.combine(fecha_cursor, datetime.min.time()))
        todos_eq.extend(eq_dia)
        todos_jug.extend(jug_dia)
        fecha_cursor += timedelta(days=1)

    if todos_eq:
        df_nuevos_eq = pd.DataFrame(todos_eq)
        df_nuevos_eq = df_nuevos_eq[~df_nuevos_eq["GAME_ID"].isin(set(df_eq["GAME_ID"]))]
        if not df_nuevos_eq.empty:
            df_eq = pd.concat([df_eq, df_nuevos_eq], ignore_index=True)

    if todos_jug:
        df_nuevos_jug = pd.DataFrame(todos_jug)
        df_nuevos_jug = df_nuevos_jug[~df_nuevos_jug["GAME_ID"].isin(set(df_jug["GAME_ID"]))]
        if not df_nuevos_jug.empty:
            df_jug = pd.concat([df_jug, df_nuevos_jug], ignore_index=True)

    # Backfill rápido de Q1-Q4 para filas sin cuartos en los últimos 25 días
    sin_q = df_eq[df_eq["Q1"].isna()]
    if not sin_q.empty:
        fechas_sin_q = sorted(sin_q["GAME_DATE"].unique())[-25:]
        mapa_q_total = {}
        for f_str in fechas_sin_q:
            mapa_q_total.update(obtener_cuartos_fecha(datetime.strptime(f_str, "%Y-%m-%d")))
            time.sleep(0.15)

        for idx, r in df_eq[df_eq["Q1"].isna()].iterrows():
            clave = (r["GAME_DATE"], r["TEAM_ABBREVIATION"])
            if clave in mapa_q_total:
                q1, q2, q3, q4 = mapa_q_total[clave]
                df_eq.at[idx, "Q1"] = q1
                df_eq.at[idx, "Q2"] = q2
                df_eq.at[idx, "Q3"] = q3
                df_eq.at[idx, "Q4"] = q4

    df_eq.to_csv("cache_equipos.csv", index=False)
    df_jug.to_csv("cache_jugadores.csv", index=False)

if __name__ == "__main__":
    main()
