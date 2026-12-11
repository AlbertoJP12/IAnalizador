import os
import re
import time
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import streamlit as st

import nba_core as core
from nba_utils import (NOMBRES_EQUIPOS, bajas_espn, cartelera_espn, limpiar_equipos,
                       limpiar_jugadores, temporada_de)

try:
    import psycopg2
except ImportError:  # la app sigue funcionando sin base de datos (solo no guarda pronósticos)
    psycopg2 = None
st.set_page_config(page_title="NBA Predictor IA v4", page_icon="🏀", layout="wide")

CARPETA = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_MODELO = os.path.join(CARPETA, "modelo_nba_v4.pkl")
TZ_MX = ZoneInfo("America/Mexico_City")
VERSION_MODELO = (re.search(r"_(v\d+)", os.path.basename(ARCHIVO_MODELO)) or [None, "v4"])[1]  # "modelo_nba_v4.pkl" -> "v4"

# Columnas de jugadores que realmente se usan (el CSV trae 72; leerlas todas es desperdicio)
COLS_JUG = {"PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "PTS",
            "FGM", "FGA", "FG3M", "FTM", "FTA", "OREB", "DREB", "REB", "STL", "AST", "BLK", "PF", "TOV"}

CONFIG_PORCENTAJES = {
    "PROB_VIS": st.column_config.NumberColumn("Prob. Visitante", format="%.1f%%"),
    "PROB_LOCAL": st.column_config.NumberColumn("Prob. Local", format="%.1f%%"),
    "CONFIANZA": st.column_config.NumberColumn("Confianza", format="%.1f%%"),
}


def leer_config(clave: str):
    """Busca primero en los Secrets de Streamlit y luego en variables de entorno."""
    try:
        valor = st.secrets[clave]
    except Exception:  # sin secrets.toml o sin esa clave
        valor = None
    return valor or os.getenv(clave)


def mostrar_tabla(df: pd.DataFrame, **kwargs):
    """st.dataframe a todo el ancho, compatible con versiones nuevas y viejas de Streamlit
    (use_container_width quedó obsoleto a favor de width='stretch')."""
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, **kwargs)


# --------------------------------------------------------------------------------------
# Base de datos (Neon PostgreSQL)
# --------------------------------------------------------------------------------------
def db_disponible() -> bool:
    return psycopg2 is not None and bool(leer_config("DATABASE_URL"))


@contextmanager
def cursor_db():
    """Abre una conexión, hace commit/rollback y SIEMPRE la cierra.

    Ojo: `with psycopg2.connect(...) as conn` solo cierra la transacción, NO la conexión;
    el código anterior filtraba una conexión por cada consulta (Neon tiene un límite bajo).
    """
    conn = psycopg2.connect(leer_config("DATABASE_URL"), connect_timeout=10)
    try:
        with conn.cursor() as cur:
            yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@st.cache_resource
def inicializar_tabla() -> bool:
    """Crea la tabla una sola vez por proceso (antes se ejecutaba en cada consulta)."""
    with cursor_db() as cur:
        cur.execute("""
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
        );""")
        # Columnas añadidas después: seguras para filas existentes (quedan en NULL)
        cur.execute("ALTER TABLE pronosticos_nba ADD COLUMN IF NOT EXISTS hora_registro TEXT;")
        cur.execute("ALTER TABLE pronosticos_nba ADD COLUMN IF NOT EXISTS version_modelo TEXT;")
    return True


# El WHERE evita sobrescribir un pronóstico que ya fue calificado: antes, volver a pulsar
# "Analizar" después del partido cambiaba el pick pero dejaba el resultado, falseando la efectividad.
SQL_UPSERT = """
INSERT INTO pronosticos_nba (game_id, fecha, local, visitante, prob_local, prob_vis,
                             pick_ia, confianza, bajas_loc, bajas_vis, ganador_real, acerto,
                             hora_registro, version_modelo)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL, NULL, %s, %s)
ON CONFLICT (game_id) DO UPDATE SET
    prob_local = EXCLUDED.prob_local, prob_vis = EXCLUDED.prob_vis,
    pick_ia = EXCLUDED.pick_ia, confianza = EXCLUDED.confianza,
    bajas_loc = EXCLUDED.bajas_loc, bajas_vis = EXCLUDED.bajas_vis,
    hora_registro = EXCLUDED.hora_registro, version_modelo = EXCLUDED.version_modelo
WHERE pronosticos_nba.ganador_real IS NULL;
"""


def guardar_pronosticos_db(df: pd.DataFrame) -> int:
    inicializar_tabla()
    ahora = datetime.now(TZ_MX).strftime("%Y-%m-%d %H:%M")
    filas = [(str(r.GAME_ID), r.FECHA, r.LOCAL, r.VISITANTE, float(r.PROB_LOCAL), float(r.PROB_VIS),
              r.PICK_IA, float(r.CONFIANZA), r.BAJAS_LOC, r.BAJAS_VIS, ahora, VERSION_MODELO) for r in df.itertuples(index=False)]
    with cursor_db() as cur:
        cur.executemany(SQL_UPSERT, filas)
    leer_historial_db.clear()
    return len(filas)


@st.cache_data(ttl=60, show_spinner=False)
def leer_historial_db() -> pd.DataFrame:
    inicializar_tabla()
    with cursor_db() as cur:
        cur.execute("""
        SELECT fecha AS "FECHA", game_id AS "GAME_ID", local AS "LOCAL", visitante AS "VISITANTE",
               prob_local AS "PROB_LOCAL", prob_vis AS "PROB_VIS", pick_ia AS "PICK_IA",
               confianza AS "CONFIANZA", bajas_loc AS "BAJAS_LOC", bajas_vis AS "BAJAS_VIS",
               ganador_real AS "GANADOR_REAL", acerto AS "ACERTO",
               hora_registro AS "HORA_REGISTRO", version_modelo AS "VERSION_MODELO"
        FROM pronosticos_nba ORDER BY fecha DESC, game_id DESC;""")
        filas = cur.fetchall()
        cols = [d[0] for d in cur.description]
    return pd.DataFrame(filas, columns=cols)


def actualizar_resultados_db(filas: list):
    """filas: [(ganador_real, acerto, game_id), ...] en una sola conexión."""
    with cursor_db() as cur:
        cur.executemany("UPDATE pronosticos_nba SET ganador_real = %s, acerto = %s "
                        "WHERE game_id = %s AND ganador_real IS NULL;", filas)
    leer_historial_db.clear()


# --------------------------------------------------------------------------------------
# Datos y modelo
# --------------------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    paquete = joblib.load(ARCHIVO_MODELO)
    if not {"modelo", "features"} <= set(paquete):
        raise ValueError("El .pkl debe contener las claves 'modelo' y 'features'.")
    return paquete


def _descargar_nba_en_vivo():
    """Opcional (NBA_LIVE=1). Requiere `pip install nba_api`. NBA.com suele bloquear los
    servidores en la nube, y esta fuente no trae puntos por cuarto."""
    from nba_api.stats.endpoints import leaguegamelog, playergamelogs
    temporada = temporada_de(datetime.now(TZ_MX).date())
    log_eq = leaguegamelog.LeagueGameLog(season=temporada, season_type_all_star="Regular Season",
                                         timeout=15).get_data_frames()[0]
    time.sleep(1.0)
    log_jug = playergamelogs.PlayerGameLogs(season_nullable=temporada, season_type_nullable="Regular Season",
                                            timeout=15).get_data_frames()[0]
    log_jug = log_jug[[c for c in log_jug.columns if c in COLS_JUG]]
    return limpiar_equipos(log_eq), limpiar_jugadores(log_jug)


@st.cache_data(ttl=3600, show_spinner="Cargando estadísticas de la temporada…")
def cargar_logs():
    """Fuente principal: los CSV que el workflow de GitHub Actions actualiza a diario con ESPN.
    Antes se intentaba NBA.com primero (hasta ~30 s de espera por cada refresco) y casi siempre
    fallaba en la nube; ahora es opt-in con NBA_LIVE=1."""
    if leer_config("NBA_LIVE") == "1":
        try:
            log_eq, log_jug = _descargar_nba_en_vivo()
            return log_eq, log_jug, "en vivo (NBA.com)"
        except Exception:
            pass
    ruta_eq, ruta_jug = os.path.join(CARPETA, "cache_equipos.csv"), os.path.join(CARPETA, "cache_jugadores.csv")
    if not (os.path.exists(ruta_eq) and os.path.exists(ruta_jug)):
        raise RuntimeError("No se encontraron cache_equipos.csv / cache_jugadores.csv. Ejecuta actualizar_nube.py.")
    log_eq = limpiar_equipos(pd.read_csv(ruta_eq))
    log_jug = limpiar_jugadores(pd.read_csv(ruta_jug, usecols=lambda c: c in COLS_JUG))
    return log_eq, log_jug, "CSV local (actualizado por GitHub Actions)"


@st.cache_data(ttl=3600, show_spinner=False)
def cargar_datos_temporada(fecha_corte: str):
    """Estadísticas calculadas SOLO con juegos anteriores a `fecha_corte` (YYYY-MM-DD)."""
    log_eq, log_jug, origen = cargar_logs()
    return core.preparar_datos(log_eq, log_jug, fecha_corte), origen


@st.cache_data(ttl=300, show_spinner=False)
def bajas_cacheadas(incluir_doubtful: bool) -> dict:
    return bajas_espn(incluir_doubtful)


@st.cache_data(ttl=300, show_spinner=False)
def cartelera_cacheada(fecha_str: str) -> list:
    return cartelera_espn(fecha_str)


def preparar_vista_bonita(df: pd.DataFrame) -> pd.DataFrame:
    df_vista = df.copy()
    for col in ["PROB_VIS", "PROB_LOCAL", "CONFIANZA"]:
        if col in df_vista.columns:
            df_vista[col] = df_vista[col] * 100
    for col_eq in ["VISITANTE", "LOCAL", "PICK_IA", "GANADOR_REAL"]:
        if col_eq in df_vista.columns:
            df_vista[col_eq] = df_vista[col_eq].map(lambda x: NOMBRES_EQUIPOS.get(x, x) if pd.notna(x) else x)
    return df_vista


def nombre(abrev: str) -> str:
    return NOMBRES_EQUIPOS.get(abrev, abrev)


def analizar_jornada(fecha_str: str, incluir_doubtful: bool) -> dict:
    datos, origen = cargar_datos_temporada(fecha_str)
    bajas = bajas_cacheadas(incluir_doubtful)
    juegos = cartelera_cacheada(fecha_str)
    paquete = cargar_modelo()

    resultados, filas_cuartos, sin_emparejar = [], [], []
    for j in juegos:
        loc, vis = j["LOCAL"], j["VISITANTE"]
        if loc not in datos.stats_eq.index or vis not in datos.stats_eq.index:
            continue
        b_loc, b_vis = bajas.get(loc, []), bajas.get(vis, [])
        prob_loc, _, _, marc = core.calcular_probabilidad(paquete, datos, loc, vis, b_loc, b_vis, fecha_str)
        prob_vis = 1 - prob_loc
        sin_emparejar += [f"{nombre(loc)}/{nombre(vis)}: {n}" for n in marc["BAJAS_SIN_EMPAREJAR"]]

        resultados.append({
            "FECHA": fecha_str, "GAME_ID": j["GAME_ID"], "LOCAL": loc, "VISITANTE": vis,
            "PROB_LOCAL": round(prob_loc, 4), "PROB_VIS": round(prob_vis, 4),
            "PICK_IA": loc if prob_loc >= 0.5 else vis, "CONFIANZA": round(max(prob_loc, prob_vis), 4),
            "BAJAS_LOC": ", ".join(b_loc) if b_loc else "Ninguna",
            "BAJAS_VIS": ", ".join(b_vis) if b_vis else "Ninguna",
            "FINALIZADO": j["FINALIZADO"],
        })
        filas_cuartos.append({
            "PARTIDO": f"{nombre(vis)} @ {nombre(loc)}",
            "Q1 (Vis-Loc)": f"{marc['Q_VIS'][0]} - {marc['Q_LOC'][0]}",
            "Q2 (Vis-Loc)": f"{marc['Q_VIS'][1]} - {marc['Q_LOC'][1]}",
            "1H TOTAL": marc["1H_TOT"],
            "Q3 (Vis-Loc)": f"{marc['Q_VIS'][2]} - {marc['Q_LOC'][2]}",
            "Q4 (Vis-Loc)": f"{marc['Q_VIS'][3]} - {marc['Q_LOC'][3]}",
            "FINAL EST.": f"{marc['PTS_VIS']} - {marc['PTS_LOC']}",
            "TOTAL PTS": marc["TOTAL"],
        })
    return {"fecha": fecha_str, "df": pd.DataFrame(resultados), "cuartos": pd.DataFrame(filas_cuartos),
            "origen": origen, "datos_hasta": datos.datos_hasta, "sin_emparejar": sin_emparejar}


def verificar_resultados() -> tuple:
    """Califica los pronósticos pendientes. Devuelve (actualizados, errores)."""
    leer_historial_db.clear()
    df_log = leer_historial_db()
    pendientes = df_log[df_log["GANADOR_REAL"].isna()]
    hoy = datetime.now(TZ_MX).strftime("%Y-%m-%d")
    ganadores, errores = {}, []
    for f in pendientes["FECHA"].unique():
        if f > hoy:
            continue
        try:
            for p in cartelera_espn(f):  # sin caché: hay que ver el resultado más reciente
                if p["GANADOR_REAL"]:
                    ganadores[p["GAME_ID"]] = p["GANADOR_REAL"]
        except Exception as e:
            errores.append(f"{f}: {e}")
    filas = [(ganadores[str(r.GAME_ID)], int(r.PICK_IA == ganadores[str(r.GAME_ID)]), str(r.GAME_ID))
             for r in pendientes.itertuples(index=False) if str(r.GAME_ID) in ganadores]
    if filas:
        actualizar_resultados_db(filas)
    return len(filas), errores


# --------------------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------------------
st.title("🏀 Analizador Predictivo NBA — Modelo v4")
try:
    paquete = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo ({ARCHIVO_MODELO}): {e}. "
             "Suele deberse a una versión distinta de scikit-learn; revisa requirements.txt.")
    st.stop()

hoy_mx = datetime.now(TZ_MX).date()
hoy_mx_str = hoy_mx.strftime("%Y-%m-%d")

tab1, tab2, tab3, tab4 = st.tabs([
    "📅 Jornada de Hoy", "📊 Bitácora y Aciertos", "🧪 Simulador de Duelos", "🎯 Proyecciones Jugadores"
])

with tab1:
    col_f, col_chk = st.columns([1, 2])
    with col_f:
        fecha_sel = st.date_input("Fecha de la jornada", value=hoy_mx)
    with col_chk:
        st.write("")
        incluir_doubtful = st.checkbox("Incluir jugadores 'Doubtful' como baja", value=True)

    fecha_str = fecha_sel.strftime("%Y-%m-%d")
    es_pasada = fecha_sel < hoy_mx
    if es_pasada:
        st.info("Fecha pasada: se calcula solo con juegos anteriores a ese día, pero las lesiones son las de "
                "hoy, así que **no se guarda** en la bitácora (contaminaría la efectividad real).")
    if not db_disponible():
        st.warning("Base de datos no configurada (DATABASE_URL): verás los pronósticos pero no se guardarán.")

    if st.button("🚀 Analizar partidos y guardar en Neon PostgreSQL", type="primary"):
        try:
            with st.spinner("Calculando probabilidades, marcadores por cuarto y bajas en vivo..."):
                analisis = analizar_jornada(fecha_str, incluir_doubtful)
        except Exception as e:
            st.error(f"No se pudo completar el análisis: {e}")
        else:
            aviso = None
            df_hoy = analisis["df"]
            if df_hoy.empty:
                aviso = ("warning", "No hay partidos programados para esta fecha.")
            elif es_pasada or not db_disponible():
                aviso = ("info", "Pronósticos calculados, sin guardar en la base de datos.")
            else:
                por_jugar = df_hoy[~df_hoy["FINALIZADO"]]  # un partido ya terminado no es un pronóstico real
                try:
                    n = guardar_pronosticos_db(por_jugar) if not por_jugar.empty else 0
                    omitidos = len(df_hoy) - len(por_jugar)
                    extra = f" ({omitidos} ya finalizados no se guardaron)" if omitidos else ""
                    aviso = ("success", f"✅ {n} pronósticos guardados en Neon PostgreSQL{extra}.")
                except Exception as e:
                    aviso = ("error", f"Se calculó, pero no se pudo guardar en la base de datos: {e}")
            st.session_state["analisis"] = {**analisis, "aviso": aviso}

    resultado = st.session_state.get("analisis")
    # Se guarda en session_state para que no desaparezca al tocar cualquier otro control
    if resultado and resultado["fecha"] == fecha_str and not resultado["df"].empty:
        st.caption(f"Fuente: {resultado['origen']} | Estadísticas hasta el {resultado['datos_hasta']:%Y-%m-%d} "
                   "| Lesiones y cartelera: ESPN en vivo")
        atraso = (pd.Timestamp(fecha_str) - resultado["datos_hasta"]).days
        if atraso > 4:
            st.warning(f"Las estadísticas tienen {atraso} días de atraso. Revisa que el workflow de GitHub Actions esté corriendo.")

        df_vista = preparar_vista_bonita(resultado["df"])
        mostrar_tabla(df_vista[["VISITANTE", "LOCAL", "PROB_VIS", "PROB_LOCAL", "PICK_IA", "CONFIANZA",
                                "BAJAS_VIS", "BAJAS_LOC"]],
                      column_config=CONFIG_PORCENTAJES, hide_index=True)
        if resultado["sin_emparejar"]:
            with st.expander(f"⚠️ {len(resultado['sin_emparejar'])} bajas de ESPN no se pudieron ubicar en la plantilla (no se contaron)"):
                st.write(", ".join(resultado["sin_emparejar"]))
        st.subheader("⏱️ Marcador Estimado y Puntos por Cuarto")
        mostrar_tabla(resultado["cuartos"], hide_index=True)
    if resultado and resultado["fecha"] == fecha_str and resultado.get("aviso"):
        getattr(st, resultado["aviso"][0])(resultado["aviso"][1])

with tab2:
    if not db_disponible():
        st.info("Configura DATABASE_URL (Secrets de Streamlit) para ver y calificar la bitácora.")
    else:
        if st.button("🔄 Verificar resultados oficiales"):
            try:
                n, errores = verificar_resultados()
                st.success(f"Bitácora actualizada ({n} partidos calificados).")
                if errores:
                    st.warning("No se pudo consultar ESPN para: " + "; ".join(errores))
            except Exception as e:
                st.error(f"No se pudo verificar: {e}")

        try:
            df_log = leer_historial_db()
        except Exception as e:
            st.error(f"No se pudo leer la bitácora: {e}")
            df_log = None

        if df_log is None:
            pass
        elif df_log.empty:
            st.info("Aún no has guardado pronósticos en Neon.")
        else:
            comp = df_log.dropna(subset=["ACERTO"])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Partidos registrados", len(df_log))
            c2.metric("Partidos evaluados", len(comp))
            c3.metric("Efectividad real IA", f"{comp['ACERTO'].mean():.1%}" if len(comp) else "Pendiente")
            if len(comp):
                gano_local = (comp["GANADOR_REAL"] == comp["LOCAL"]).astype(float)
                c4.metric("Brier (0.25 = al azar, menor es mejor)", f"{((comp['PROB_LOCAL'] - gano_local) ** 2).mean():.3f}")
            else:
                c4.metric("Brier", "Pendiente")
            df_log_vista = preparar_vista_bonita(df_log)
            mostrar_tabla(df_log_vista[["FECHA", "VISITANTE", "LOCAL", "PROB_VIS", "PROB_LOCAL", "PICK_IA",
                                        "CONFIANZA", "GANADOR_REAL", "ACERTO", "HORA_REGISTRO"]],
                          column_config=CONFIG_PORCENTAJES, hide_index=True)

with tab3:
    if st.checkbox("Activar simulador de duelos"):
        try:
            datos, _ = cargar_datos_temporada(hoy_mx_str)
        except Exception as e:
            st.error(f"No se pudieron cargar las estadísticas: {e}")
        else:
            equipos = sorted(datos.stats_eq.index.tolist())
            col1, col2 = st.columns(2)
            with col1:
                eq_loc = st.selectbox("Equipo Local", equipos, index=equipos.index("BOS") if "BOS" in equipos else 0,
                                      format_func=nombre)
                bajas_sim_loc = st.multiselect(f"Bajas en {nombre(eq_loc)}", datos.plantilla(eq_loc).index.tolist())
            with col2:
                eq_vis = st.selectbox("Equipo Visitante", equipos, index=equipos.index("LAL") if "LAL" in equipos else 1,
                                      format_func=nombre)
                bajas_sim_vis = st.multiselect(f"Bajas en {nombre(eq_vis)}", datos.plantilla(eq_vis).index.tolist())

            if eq_loc != eq_vis:
                p_loc, _, _, marc = core.calcular_probabilidad(
                    paquete, datos, eq_loc, eq_vis, bajas_sim_loc, bajas_sim_vis, hoy_mx_str)
                st.subheader(f"Resultado estimado: {nombre(eq_loc)} {p_loc:.1%} — {1 - p_loc:.1%} {nombre(eq_vis)}")
                st.progress(float(p_loc))
                st.caption(
                    f"Marcador proyectado: {nombre(eq_vis)} {marc['PTS_VIS']} - {marc['PTS_LOC']} {nombre(eq_loc)} "
                    f"(1H: {marc['1H_TOT']} | Total: {marc['TOTAL']} pts) | "
                    f"Cuartos Vis: {marc['Q_VIS']} | Cuartos Loc: {marc['Q_LOC']}")
            else:
                st.info("Elige dos equipos distintos.")

with tab4:
    st.subheader("Proyección individual por partido (PTS, REB, AST, PRA, Triples, Stocks)")
    fecha_proj = st.date_input("Selecciona fecha del partido", value=hoy_mx, key="fecha_proj")
    fecha_proj_str = fecha_proj.strftime("%Y-%m-%d")
    try:
        juegos_proj = cartelera_cacheada(fecha_proj_str)
    except Exception as e:
        st.error(f"No se pudo consultar la cartelera de ESPN: {e}")
        juegos_proj = None

    if juegos_proj:
        opciones = {f"{nombre(j['VISITANTE'])} @ {nombre(j['LOCAL'])}": j for j in juegos_proj}
        partido = opciones[st.selectbox("Elige el partido a analizar", list(opciones.keys()))]
        loc, vis = partido["LOCAL"], partido["VISITANTE"]
        try:
            datos, _ = cargar_datos_temporada(fecha_proj_str)
            bajas = bajas_cacheadas(True)
            if loc not in datos.stats_eq.index or vis not in datos.stats_eq.index:
                raise ValueError("Aún no hay estadísticas suficientes de alguno de los equipos.")
            df_vis_proj = core.proyectar_jugadores_partido(datos, vis, loc, bajas.get(vis, []), False, fecha_proj_str)
            df_loc_proj = core.proyectar_jugadores_partido(datos, loc, vis, bajas.get(loc, []), True, fecha_proj_str)
        except Exception as e:
            st.error(f"No se pudo calcular la proyección: {e}")
        else:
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
                st.markdown(f"**{nombre(vis)} (Visitante)**")
                mostrar_tabla(df_vis_proj, column_config=config_jug, hide_index=True)
            with c_loc:
                st.markdown(f"**{nombre(loc)} (Local)**")
                mostrar_tabla(df_loc_proj, column_config=config_jug, hide_index=True)
    elif juegos_proj is not None:
        st.info("No hay partidos programados para la fecha seleccionada.")
