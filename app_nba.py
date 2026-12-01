import os
import time
import joblib
import psycopg2
import requests
import pandas as pd
import streamlit as st
from datetime import datetime
from zoneinfo import ZoneInfo
from nba_api.stats.endpoints import leaguegamelog, playergamelogs

st.set_page_config(page_title="NBA Predictor IA v3", page_icon="🏀", layout="wide")

ARCHIVO_MODELO = "modelo_nba_v3.pkl"
MAPA_ESPN = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}

NOMBRES_EQUIPOS = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards"
}

CONFIG_PORCENTAJES = {
    "PROB_VIS": st.column_config.NumberColumn("Prob. Visitante", format="%.1f%%"),
    "PROB_LOCAL": st.column_config.NumberColumn("Prob. Local", format="%.1f%%"),
    "CONFIANZA": st.column_config.NumberColumn("Confianza", format="%.1f%%"),
}

# --- CONEXIÓN Y OPERACIONES EN NEON POSTGRESQL ---
def get_db_connection():
    db_url = st.secrets.get("DATABASE_URL") or os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("Falta configurar DATABASE_URL en los Secrets de Streamlit.")
    return psycopg2.connect(db_url)

def inicializar_tabla():
    query = """
    CREATE TABLE IF NOT EXISTS pronosticos_nba (
        game_id VARCHAR(32) PRIMARY KEY,
        fecha VARCHAR(10) NOT NULL,
        local VARCHAR(10) NOT NULL,
        visitante VARCHAR(10) NOT NULL,
        prob_local DOUBLE PRECISION NOT NULL,
        prob_vis DOUBLE PRECISION NOT NULL,
        pick_ia VARCHAR(10) NOT NULL,
        confianza DOUBLE PRECISION NOT NULL,
        bajas_loc TEXT,
        bajas_vis TEXT,
        ganador_real VARCHAR(10),
        acerto INTEGER
    );
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)

def guardar_pronosticos_db(df_hoy: pd.DataFrame):
    inicializar_tabla()
    upsert_sql = """
    INSERT INTO pronosticos_nba (
        game_id, fecha, local, visitante, prob_local, prob_vis,
        pick_ia, confianza, bajas_loc, bajas_vis, ganador_real, acerto
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (game_id) DO UPDATE SET
        prob_local = EXCLUDED.prob_local,
        prob_vis = EXCLUDED.prob_vis,
        pick_ia = EXCLUDED.pick_ia,
        confianza = EXCLUDED.confianza,
        bajas_loc = EXCLUDED.bajas_loc,
        bajas_vis = EXCLUDED.bajas_vis;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            for _, r in df_hoy.iterrows():
                cur.execute(upsert_sql, (
                    str(r["GAME_ID"]), r["FECHA"], r["LOCAL"], r["VISITANTE"],
                    float(r["PROB_LOCAL"]), float(r["PROB_VIS"]),
                    r["PICK_IA"], float(r["CONFIANZA"]),
                    r["BAJAS_LOC"], r["BAJAS_VIS"], None, None
                ))

def leer_historial_db() -> pd.DataFrame:
    inicializar_tabla()
    query = """
    SELECT
        fecha AS "FECHA", game_id AS "GAME_ID", local AS "LOCAL", visitante AS "VISITANTE",
        prob_local AS "PROB_LOCAL", prob_vis AS "PROB_VIS", pick_ia AS "PICK_IA",
        confianza AS "CONFIANZA", bajas_loc AS "BAJAS_LOC", bajas_vis AS "BAJAS_VIS",
        ganador_real AS "GANADOR_REAL", acerto AS "ACERTO"
    FROM pronosticos_nba
    ORDER BY fecha DESC, game_id DESC;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            filas = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
    return pd.DataFrame(filas, columns=cols)

def actualizar_resultado_db(game_id: str, ganador_real: str, acerto: int):
    sql = "UPDATE pronosticos_nba SET ganador_real = %s, acerto = %s WHERE game_id = %s;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (ganador_real, int(acerto), str(game_id)))

# --- FUNCIONES DEL MODELO Y API ---
def preparar_vista_bonita(df: pd.DataFrame) -> pd.DataFrame:
    df_vista = df.copy()
    for col in ["PROB_VIS", "PROB_LOCAL", "CONFIANZA"]:
        if col in df_vista.columns:
            df_vista[col] = df_vista[col] * 100
    for col_eq in ["VISITANTE", "LOCAL", "PICK_IA", "GANADOR_REAL"]:
        if col_eq in df_vista.columns:
            df_vista[col_eq] = df_vista[col_eq].map(lambda x: NOMBRES_EQUIPOS.get(x, x) if pd.notna(x) else x)
    return df_vista

@st.cache_resource
def cargar_modelo():
    return joblib.load(ARCHIVO_MODELO)

def obtener_bajas_espn(incluir_doubtful=True):
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    datos = resp.json()
    estados = {"Out", "Doubtful"} if incluir_doubtful else {"Out"}
    bajas = {}
    for eq in datos.get("injuries", []):
        les = eq.get("injuries", [])
        if not les:
            continue
        abrev = les[0].get("athlete", {}).get("team", {}).get("abbreviation")
        if not abrev:
            continue
        abrev_nba = MAPA_ESPN.get(abrev, abrev)
        nombres = [i["athlete"]["displayName"] for i in les if i.get("status") in estados and i.get("athlete")]
        if nombres:
            bajas[abrev_nba] = nombres
    return bajas

def obtener_cartelera_espn(fecha_str: str):
    fecha_espn = fecha_str.replace("-", "")
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={fecha_espn}"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    datos = resp.json()
    partidos = []
    for ev in datos.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        equipos = comp.get("competitors", [])
        loc = next((MAPA_ESPN.get(e["team"]["abbreviation"], e["team"]["abbreviation"]) for e in equipos if e.get("homeAway") == "home"), None)
        vis = next((MAPA_ESPN.get(e["team"]["abbreviation"], e["team"]["abbreviation"]) for e in equipos if e.get("homeAway") == "away"), None)
        ganador = next((MAPA_ESPN.get(e["team"]["abbreviation"], e["team"]["abbreviation"]) for e in equipos if e.get("winner") is True), None)
        if loc and vis:
            partidos.append({"GAME_ID": ev["id"], "LOCAL": loc, "VISITANTE": vis, "GANADOR_REAL": ganador})
    return partidos

@st.cache_data(ttl=3600)
def cargar_datos_temporada():
    origen = "en vivo (NBA.com)"
    try:
        log_eq = leaguegamelog.LeagueGameLog(season="2026-27", season_type_all_star="Regular Season", timeout=15).get_data_frames()[0]
        time.sleep(1.0)
        log_jug = playergamelogs.PlayerGameLogs(season_nullable="2026-27", season_type_nullable="Regular Season", timeout=15).get_data_frames()[0]
    except Exception:
        if os.path.exists("cache_equipos.csv") and os.path.exists("cache_jugadores.csv"):
            log_eq = pd.read_csv("cache_equipos.csv")
            log_jug = pd.read_csv("cache_jugadores.csv")
            origen = "respaldo local (cache CSV)"
        else:
            raise RuntimeError("NBA.com bloqueó la conexión en la nube y no se encontraron los archivos cache CSV.")

    log_eq["GAME_DATE"] = pd.to_datetime(log_eq["GAME_DATE"], format="mixed")
    log_eq["GANO"] = (log_eq["WL"] == "W").astype(int)
    log_eq["POSESIONES"] = log_eq["FGA"] + 0.44 * log_eq["FTA"] - log_eq["OREB"] + log_eq["TOV"]
    log_eq["OFF_RTG"] = 100 * (log_eq["PTS"] / log_eq["POSESIONES"])
    log_eq["TS_PCT"] = log_eq["PTS"] / (2 * (log_eq["FGA"] + 0.44 * log_eq["FTA"]))

    cols_rival = ["GAME_ID", "TEAM_ID", "OFF_RTG"]
    for c in ["Q1", "Q2", "Q3", "Q4"]:
        if c in log_eq.columns:
            cols_rival.append(c)

    rivales = log_eq[cols_rival].rename(columns={
        "TEAM_ID": "RIVAL_ID", "OFF_RTG": "DEF_RTG",
        "Q1": "Q1_PER", "Q2": "Q2_PER", "Q3": "Q3_PER", "Q4": "Q4_PER"
    })
    df_eq = pd.merge(log_eq, rivales, on="GAME_ID")
    df_eq = df_eq[df_eq["TEAM_ID"] != df_eq["RIVAL_ID"]].copy()
    df_eq["NET_RTG"] = df_eq["OFF_RTG"] - df_eq["DEF_RTG"]
    df_eq = df_eq.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)

    metricas = ["OFF_RTG", "DEF_RTG", "NET_RTG", "TS_PCT", "REB", "TOV", "PLUS_MINUS", "GANO", "POSESIONES"]
    prom_5 = df_eq.groupby("TEAM_ABBREVIATION").tail(5).groupby("TEAM_ABBREVIATION")[metricas].mean().add_suffix("_5")
    prom_15 = df_eq.groupby("TEAM_ABBREVIATION").tail(15).groupby("TEAM_ABBREVIATION")[metricas].mean().add_suffix("_15")
    stats_eq = pd.concat([prom_5, prom_15], axis=1)
    ultima_fecha = df_eq.groupby("TEAM_ABBREVIATION")["GAME_DATE"].max()

    # Promedios reales por cuarto (anotados y permitidos en últimos 12 juegos con linescores)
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
        stats_cuartos[eq] = {
            "ANOT": [pts_base * w for w in [0.256, 0.252, 0.248, 0.244]],
            "PERM": [def_base * w for w in [0.256, 0.252, 0.248, 0.244]],
        }

    log_jug["GAME_DATE"] = pd.to_datetime(log_jug["GAME_DATE"], format="mixed")
    log_jug = log_jug.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)

    for col_j in ["REB", "FG3M", "STL", "BLK"]:
        if col_j not in log_jug.columns:
            log_jug[col_j] = (log_jug["OREB"] + log_jug["DREB"]) if col_j == "REB" else 0.0

    log_jug["STOCKS"] = log_jug["STL"] + log_jug["BLK"]
    log_jug["GMSC"] = (
        log_jug["PTS"] + 0.4 * log_jug["FGM"] - 0.7 * log_jug["FGA"]
        - 0.4 * (log_jug["FTA"] - log_jug["FTM"]) + 0.7 * log_jug["OREB"]
        + 0.3 * log_jug["DREB"] + log_jug["STL"] + 0.7 * log_jug["AST"]
        + 0.7 * log_jug["BLK"] - 0.4 * log_jug["PF"] - log_jug["TOV"]
    )
    gmsc_jug = log_jug.groupby(["TEAM_ABBREVIATION", "PLAYER_NAME"]).tail(15).groupby(["TEAM_ABBREVIATION", "PLAYER_NAME"])["GMSC"].mean()
    fuerza_hab = gmsc_jug.groupby("TEAM_ABBREVIATION").apply(lambda s: s.nlargest(9).sum())

    cols_proj = ["PTS", "REB", "AST", "FG3M", "STOCKS", "GMSC"]
    p5 = log_jug.groupby(["TEAM_ABBREVIATION", "PLAYER_NAME"]).tail(5).groupby(["TEAM_ABBREVIATION", "PLAYER_NAME"])[cols_proj].mean()
    p15 = log_jug.groupby(["TEAM_ABBREVIATION", "PLAYER_NAME"]).tail(15).groupby(["TEAM_ABBREVIATION", "PLAYER_NAME"])[cols_proj].mean()
    stats_jug = (0.6 * p5 + 0.4 * p15).reset_index()

    return stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, stats_jug, stats_cuartos, origen

def calcular_probabilidad(paquete, stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, stats_cuartos, loc, vis, bajas_loc, bajas_vis, fecha_str):
    modelo, features = paquete["modelo"], paquete["features"]
    fecha_dt = pd.to_datetime(fecha_str)

    def perdida(eq, lista):
        total = 0.0
        if eq not in gmsc_jug.index:
            return total
        plantilla = gmsc_jug.loc[eq]
        for nom in lista:
            apellido = nom.split()[-1]
            coinc = plantilla[plantilla.index.str.contains(apellido, case=False, na=False)]
            if not coinc.empty:
                total += coinc.iloc[0]
        return total

    imp_loc = perdida(loc, bajas_loc)
    imp_vis = perdida(vis, bajas_vis)
    f_loc = fuerza_hab.loc[loc] - imp_loc
    f_vis = fuerza_hab.loc[vis] - imp_vis

    s_loc, s_vis = stats_eq.loc[loc], stats_eq.loc[vis]
    desc_loc = min((fecha_dt - ultima_fecha.loc[loc]).days, 7)
    desc_vis = min((fecha_dt - ultima_fecha.loc[vis]).days, 7)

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
        "DIF_IMPACTO_BAJAS": imp_vis - imp_loc
    }
    prob_loc = modelo.predict_proba(pd.DataFrame([fila])[features])[0][1]

    # Factor de impacto por lesiones en anotación y ritmo (hasta -14% cuando faltan varias estrellas)
    ratio_baja_loc = min(imp_loc / max(fuerza_hab.loc[loc], 1.0), 0.45)
    ratio_baja_vis = min(imp_vis / max(fuerza_hab.loc[vis], 1.0), 0.45)
    penal_loc = (1.0 - ratio_baja_loc * 0.32) * 1.012
    penal_vis = (1.0 - ratio_baja_vis * 0.32) * 0.988

    # Cruce cuarto por cuarto: promedio entre lo que anota el ataque y lo que permite el rival
    q_anot_loc = stats_cuartos[loc]["ANOT"]
    q_perm_vis = stats_cuartos[vis]["PERM"]
    q_anot_vis = stats_cuartos[vis]["ANOT"]
    q_perm_loc = stats_cuartos[loc]["PERM"]

    q_loc = [round(((q_anot_loc[i] * 0.55 + q_perm_vis[i] * 0.45) * penal_loc), 1) for i in range(4)]
    q_vis = [round(((q_anot_vis[i] * 0.55 + q_perm_loc[i] * 0.45) * penal_vis), 1) for i in range(4)]

    marcador = {
        "PTS_LOC": round(sum(q_loc), 1), "PTS_VIS": round(sum(q_vis), 1),
        "TOTAL": round(sum(q_loc) + sum(q_vis), 1),
        "1H_TOT": round(q_loc[0] + q_loc[1] + q_vis[0] + q_vis[1], 1),
        "Q_LOC": q_loc, "Q_VIS": q_vis
    }
    return prob_loc, desc_loc, desc_vis, marcador

def proyectar_jugadores_partido(stats_eq, fuerza_hab, stats_jug, eq, rival, bajas_eq, es_local: bool):
    plantilla = stats_jug[stats_jug["TEAM_ABBREVIATION"] == eq].copy()
    if plantilla.empty:
        return pd.DataFrame()

    apellidos_baja = [b.split()[-1].lower() for b in bajas_eq]
    def esta_lesionado(nombre):
        nom_low = nombre.lower()
        return any(ap in nom_low for ap in apellidos_baja)

    gmsc_perdido = plantilla[plantilla["PLAYER_NAME"].apply(esta_lesionado)]["GMSC"].sum()
    plantilla = plantilla[~plantilla["PLAYER_NAME"].apply(esta_lesionado)].copy()

    def_liga = stats_eq["DEF_RTG_15"].mean()
    def_rival = stats_eq.loc[rival, "DEF_RTG_15"]
    factor_rival = def_rival / def_liga

    factor_local = 1.015 if es_local else 0.985
    f_hab = fuerza_hab.loc[eq] if eq in fuerza_hab.index else 100.0
    factor_uso = 1.0 + min((gmsc_perdido / max(f_hab, 1.0)) * 0.25, 0.10)

    mult_ofensivo = factor_rival * factor_local * factor_uso
    mult_rebotes = (1.0 + (factor_rival - 1.0) * 0.4) * (1.0 + min((gmsc_perdido / max(f_hab, 1.0)) * 0.15, 0.06))

    plantilla["PTS_PROY"] = (plantilla["PTS"] * mult_ofensivo).round(1)
    plantilla["REB_PROY"] = (plantilla["REB"] * mult_rebotes).round(1)
    plantilla["AST_PROY"] = (plantilla["AST"] * mult_ofensivo).round(1)
    plantilla["PRA_PROY"] = (plantilla["PTS_PROY"] + plantilla["REB_PROY"] + plantilla["AST_PROY"]).round(1)
    plantilla["3PM_PROY"] = (plantilla["FG3M"] * mult_ofensivo).round(1)
    plantilla["STK_PROY"] = (plantilla["STOCKS"] * factor_local).round(1)

    return plantilla.sort_values("GMSC", ascending=False).head(8)[
        ["PLAYER_NAME", "PTS_PROY", "REB_PROY", "AST_PROY", "PRA_PROY", "3PM_PROY", "STK_PROY"]
    ]

# --- INTERFAZ VISUAL ---
st.title("🏀 Analizador Predictivo NBA — Modelo v3")
paquete = cargar_modelo()

tab1, tab2, tab3, tab4 = st.tabs([
    "📅 Jornada de Hoy",
    "📊 Bitácora y Aciertos",
    "🧪 Simulador de Duelos",
    "🎯 Proyecciones Jugadores"
])

with tab1:
    fecha_mx = datetime.now(ZoneInfo("America/Mexico_City")).date()
    col_f, col_chk = st.columns([1, 2])
    with col_f:
        fecha_sel = st.date_input("Fecha de la jornada", value=fecha_mx)
    with col_chk:
        st.write("")
        incluir_doubtful = st.checkbox("Incluir jugadores 'Doubtful' como baja", value=True)

    hoy = fecha_sel.strftime("%Y-%m-%d")

    if st.button("🚀 Analizar partidos y guardar en Neon PostgreSQL", type="primary"):
        with st.spinner("Calculando probabilidades, marcadores por cuarto y bajas en vivo..."):
            stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, _, stats_cuartos, origen = cargar_datos_temporada()
            bajas_espn = obtener_bajas_espn(incluir_doubtful)
            juegos = obtener_cartelera_espn(hoy)

            resultados = []
            filas_cuartos = []

            for j in juegos:
                loc, vis = j["LOCAL"], j["VISITANTE"]
                if loc not in stats_eq.index or vis not in stats_eq.index:
                    continue

                b_loc = bajas_espn.get(loc, [])
                b_vis = bajas_espn.get(vis, [])
                prob_loc, _, _, marc = calcular_probabilidad(
                    paquete, stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, stats_cuartos, loc, vis, b_loc, b_vis, hoy
                )
                prob_vis = 1 - prob_loc
                pick = loc if prob_loc >= 0.5 else vis
                conf = max(prob_loc, prob_vis)

                resultados.append({
                    "FECHA": hoy, "GAME_ID": str(j["GAME_ID"]),
                    "LOCAL": loc, "VISITANTE": vis,
                    "PROB_LOCAL": round(prob_loc, 4), "PROB_VIS": round(prob_vis, 4),
                    "PICK_IA": pick, "CONFIANZA": round(conf, 4),
                    "BAJAS_LOC": ", ".join(b_loc) if b_loc else "Ninguna",
                    "BAJAS_VIS": ", ".join(b_vis) if b_vis else "Ninguna",
                    "GANADOR_REAL": None, "ACERTO": None
                })

                filas_cuartos.append({
                    "PARTIDO": f"{NOMBRES_EQUIPOS.get(vis, vis)} @ {NOMBRES_EQUIPOS.get(loc, loc)}",
                    "Q1 (Vis-Loc)": f"{marc['Q_VIS'][0]} - {marc['Q_LOC'][0]}",
                    "Q2 (Vis-Loc)": f"{marc['Q_VIS'][1]} - {marc['Q_LOC'][1]}",
                    "1H TOTAL": marc["1H_TOT"],
                    "Q3 (Vis-Loc)": f"{marc['Q_VIS'][2]} - {marc['Q_LOC'][2]}",
                    "Q4 (Vis-Loc)": f"{marc['Q_VIS'][3]} - {marc['Q_LOC'][3]}",
                    "FINAL EST.": f"{marc['PTS_VIS']} - {marc['PTS_LOC']}",
                    "TOTAL PTS": marc["TOTAL"]
                })

            if resultados:
                st.caption(f"Fuente de estadísticas base: {origen} | Lesiones y cartelera: ESPN en vivo")
                df_hoy = pd.DataFrame(resultados)
                df_vista = preparar_vista_bonita(df_hoy)
                st.dataframe(
                    df_vista[["VISITANTE", "LOCAL", "PROB_VIS", "PROB_LOCAL", "PICK_IA", "CONFIANZA", "BAJAS_VIS", "BAJAS_LOC"]],
                    column_config=CONFIG_PORCENTAJES,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("⏱️ Marcador Estimado y Puntos por Cuarto")
                st.dataframe(pd.DataFrame(filas_cuartos), use_container_width=True, hide_index=True)

                guardar_pronosticos_db(df_hoy)
                st.success(f"✅ {len(df_hoy)} pronósticos guardados permanentemente en Neon PostgreSQL.")
            else:
                st.warning("No hay partidos programados para esta fecha.")

with tab2:
    if st.button("🔄 Verificar resultados oficiales"):
        df_log = leer_historial_db()
        fechas_pendientes = df_log[df_log["GANADOR_REAL"].isna()]["FECHA"].unique()
        ganadores = {}
        for f in fechas_pendientes:
            for p in obtener_cartelera_espn(f):
                if p["GANADOR_REAL"]:
                    ganadores[str(p["GAME_ID"])] = p["GANADOR_REAL"]

        actualizados = 0
        for _, r in df_log[df_log["GANADOR_REAL"].isna()].iterrows():
            gid = str(r["GAME_ID"])
            if gid in ganadores:
                real = ganadores[gid]
                actualizar_resultado_db(gid, real, int(r["PICK_IA"] == real))
                actualizados += 1
        st.success(f"Bitácora actualizada ({actualizados} partidos calificados).")

    df_log = leer_historial_db()
    if not df_log.empty:
        comp = df_log.dropna(subset=["ACERTO"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Partidos registrados", len(df_log))
        c2.metric("Partidos evaluados", len(comp))
        c3.metric("Efectividad real IA", f"{comp['ACERTO'].mean():.1%}" if len(comp) > 0 else "Pendiente")

        df_log_vista = preparar_vista_bonita(df_log)
        st.dataframe(
            df_log_vista[["FECHA", "VISITANTE", "LOCAL", "PROB_VIS", "PROB_LOCAL", "PICK_IA", "CONFIANZA", "GANADOR_REAL", "ACERTO"]],
            column_config=CONFIG_PORCENTAJES,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Aún no has guardado pronósticos en Neon.")

with tab3:
    if st.checkbox("Activar simulador de duelos"):
        stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, _, stats_cuartos, _ = cargar_datos_temporada()
        equipos = sorted(stats_eq.index.tolist())
        col1, col2 = st.columns(2)
        with col1:
            eq_loc = st.selectbox(
                "Equipo Local", equipos,
                index=equipos.index("BOS") if "BOS" in equipos else 0,
                format_func=lambda x: NOMBRES_EQUIPOS.get(x, x)
            )
            bajas_sim_loc = st.multiselect(f"Bajas en {NOMBRES_EQUIPOS.get(eq_loc, eq_loc)}", gmsc_jug.loc[eq_loc].index.tolist())
        with col2:
            eq_vis = st.selectbox(
                "Equipo Visitante", equipos,
                index=equipos.index("LAL") if "LAL" in equipos else 1,
                format_func=lambda x: NOMBRES_EQUIPOS.get(x, x)
            )
            bajas_sim_vis = st.multiselect(f"Bajas en {NOMBRES_EQUIPOS.get(eq_vis, eq_vis)}", gmsc_jug.loc[eq_vis].index.tolist())

        if eq_loc != eq_vis:
            fecha_sim = datetime.now(ZoneInfo("America/Mexico_City")).strftime("%Y-%m-%d")
            p_loc, _, _, marc = calcular_probabilidad(
                paquete, stats_eq, ultima_fecha, gmsc_jug, fuerza_hab, stats_cuartos,
                eq_loc, eq_vis, bajas_sim_loc, bajas_sim_vis, fecha_sim
            )
            nom_loc = NOMBRES_EQUIPOS.get(eq_loc, eq_loc)
            nom_vis = NOMBRES_EQUIPOS.get(eq_vis, eq_vis)
            st.subheader(f"Resultado estimado: {nom_loc} {p_loc:.1%} — {1 - p_loc:.1%} {nom_vis}")
            st.progress(float(p_loc))
            st.caption(
                f"Marcador proyectado: {nom_vis} {marc['PTS_VIS']} - {marc['PTS_LOC']} {nom_loc} "
                f"(1H: {marc['1H_TOT']} | Total: {marc['TOTAL']} pts) | "
                f"Cuartos Vis: {marc['Q_VIS']} | Cuartos Loc: {marc['Q_LOC']}"
            )

with tab4:
    st.subheader("Proyección individual por partido (PTS, REB, AST, PRA, Triples, Stocks)")
    fecha_proj_mx = datetime.now(ZoneInfo("America/Mexico_City")).date()
    fecha_proj = st.date_input("Selecciona fecha del partido", value=fecha_proj_mx, key="fecha_proj")
    juegos_proj = obtener_cartelera_espn(fecha_proj.strftime("%Y-%m-%d"))

    if juegos_proj:
        opciones_partidos = {
            f"{NOMBRES_EQUIPOS.get(j['VISITANTE'], j['VISITANTE'])} @ {NOMBRES_EQUIPOS.get(j['LOCAL'], j['LOCAL'])}": j
            for j in juegos_proj
        }
        duelo_sel = st.selectbox("Elige el partido a analizar", list(opciones_partidos.keys()))
        partido = opciones_partidos[duelo_sel]

        stats_eq, _, _, fuerza_hab, stats_jug, _, _ = cargar_datos_temporada()
        bajas_espn = obtener_bajas_espn(incluir_doubtful=True)

        loc, vis = partido["LOCAL"], partido["VISITANTE"]
        df_vis_proj = proyectar_jugadores_partido(stats_eq, fuerza_hab, stats_jug, vis, loc, bajas_espn.get(vis, []), es_local=False)
        df_loc_proj = proyectar_jugadores_partido(stats_eq, fuerza_hab, stats_jug, loc, vis, bajas_espn.get(loc, []), es_local=True)

        config_jug = {
            "PLAYER_NAME": "Jugador",
            "PTS_PROY": st.column_config.NumberColumn("PTS", format="%.1f"),
            "REB_PROY": st.column_config.NumberColumn("REB", format="%.1f"),
            "AST_PROY": st.column_config.NumberColumn("AST", format="%.1f"),
            "PRA_PROY": st.column_config.NumberColumn("PRA", format="%.1f"),
            "3PM_PROY": st.column_config.NumberColumn("3PM", format="%.1f"),
            "STK_PROY": st.column_config.NumberColumn("STL+BLK", format="%.1f"),
        }

        c_vis, c_loc = st.columns(2)
        with c_vis:
            st.markdown(f"**{NOMBRES_EQUIPOS.get(vis, vis)} (Visitante)**")
            st.dataframe(df_vis_proj, column_config=config_jug, use_container_width=True, hide_index=True)
        with c_loc:
            st.markdown(f"**{NOMBRES_EQUIPOS.get(loc, loc)} (Local)**")
            st.dataframe(df_loc_proj, column_config=config_jug, use_container_width=True, hide_index=True)
    else:
        st.info("No hay partidos programados para la fecha seleccionada.")
