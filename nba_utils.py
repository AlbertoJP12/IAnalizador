"""Utilidades compartidas por la app (Streamlit) y el actualizador (GitHub Actions).

No importa Streamlit a propósito: así se puede usar y probar desde cualquier lado.
"""
import re
import time
import unicodedata
from datetime import date, datetime, timezone

import pandas as pd
import requests

# --------------------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------------------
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
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}

# TEAM_ID oficial de la NBA. ESPN usa otros IDs (1-30); unificamos todo a los de la NBA
# para que un mismo equipo no tenga dos IDs distintos en el CSV.
TEAM_IDS = {
    "ATL": 1610612737, "BKN": 1610612751, "BOS": 1610612738, "CHA": 1610612766,
    "CHI": 1610612741, "CLE": 1610612739, "DAL": 1610612742, "DEN": 1610612743,
    "DET": 1610612765, "GSW": 1610612744, "HOU": 1610612745, "IND": 1610612754,
    "LAC": 1610612746, "LAL": 1610612747, "MEM": 1610612763, "MIA": 1610612748,
    "MIL": 1610612749, "MIN": 1610612750, "NOP": 1610612740, "NYK": 1610612752,
    "OKC": 1610612760, "ORL": 1610612753, "PHI": 1610612755, "PHX": 1610612756,
    "POR": 1610612757, "SAC": 1610612758, "SAS": 1610612759, "TOR": 1610612761,
    "UTA": 1610612762, "WAS": 1610612764,
}
_NOMBRE_A_ABREV = {v: k for k, v in NOMBRES_EQUIPOS.items()}


def norm_abrev(abrev: str) -> str:
    return MAPA_ESPN.get(abrev, abrev)


def temporada_de(fecha: date) -> str:
    """2026-11-30 -> '2026-27'. La temporada NBA arranca en octubre."""
    anio = fecha.year if fecha.month >= 10 else fecha.year - 1
    return f"{anio}-{str(anio + 1)[-2:]}"


# --------------------------------------------------------------------------------------
# HTTP con reintentos (ESPN a veces responde 5xx o se corta la conexión)
# --------------------------------------------------------------------------------------
def get_json(url: str, intentos: int = 3, timeout: int = 15) -> dict:
    ultimo_error = None
    for i in range(intentos):
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (IAnalizador)"})
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as e:
            ultimo_error = e
            if i < intentos - 1:
                time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"Falló la consulta a {url} tras {intentos} intentos: {ultimo_error}")


URL_ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"


def bajas_espn(incluir_doubtful: bool = True) -> dict:
    """{'LAL': ['Nombre Apellido', ...]} con los jugadores Out (y Doubtful si se pide)."""
    datos = get_json(f"{URL_ESPN}/injuries", intentos=2, timeout=10)
    estados = {"Out", "Doubtful"} if incluir_doubtful else {"Out"}
    bajas = {}
    for eq in datos.get("injuries", []):
        lesiones = eq.get("injuries", [])
        if not lesiones:
            continue
        abrev = lesiones[0].get("athlete", {}).get("team", {}).get("abbreviation")
        if not abrev:  # respaldo: identificar el equipo por su nombre completo
            abrev = _NOMBRE_A_ABREV.get(eq.get("displayName", ""))
        if not abrev:
            continue
        nombres = [i["athlete"]["displayName"] for i in lesiones
                   if i.get("status") in estados and i.get("athlete", {}).get("displayName")]
        if nombres:
            bajas[norm_abrev(abrev)] = nombres
    return bajas


SQL_CREAR_TABLA = """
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
);"""
SQL_COLUMNAS_NUEVAS = (
    "ALTER TABLE pronosticos_nba ADD COLUMN IF NOT EXISTS hora_registro TEXT;",
    "ALTER TABLE pronosticos_nba ADD COLUMN IF NOT EXISTS version_modelo TEXT;",
)
# El WHERE evita sobrescribir un pronóstico ya calificado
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


def cartelera_espn(fecha_str: str) -> list:
    """Partidos del día (YYYY-MM-DD). Incluye si ya terminaron y quién ganó."""
    datos = get_json(f"{URL_ESPN}/scoreboard?dates={fecha_str.replace('-', '')}", intentos=2, timeout=10)
    partidos = []
    for ev in datos.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        equipos = comp.get("competitors", [])

        def abrev_de(filtro):
            return next((norm_abrev(e["team"]["abbreviation"]) for e in equipos if filtro(e)), None)

        loc = abrev_de(lambda e: e.get("homeAway") == "home")
        vis = abrev_de(lambda e: e.get("homeAway") == "away")
        ganador = abrev_de(lambda e: e.get("winner") is True)
        tipo = comp.get("status", {}).get("type", {})
        terminado = bool(tipo.get("completed", False))
        estado = tipo.get("state") if tipo.get("state") in ("pre", "in", "post") else ("post" if terminado else "pre")
        try:  # ESPN: "2026-12-11T00:30Z"
            fecha_utc = datetime.fromisoformat(str(ev.get("date") or comp.get("date")).replace("Z", "+00:00"))
            if fecha_utc.tzinfo is None:
                fecha_utc = fecha_utc.replace(tzinfo=timezone.utc)
        except ValueError:
            fecha_utc = None
        if loc and vis:
            partidos.append({
                "GAME_ID": str(ev["id"]), "LOCAL": loc, "VISITANTE": vis,
                "GANADOR_REAL": ganador if terminado else None, "FINALIZADO": terminado,
                "ESTADO": estado, "FECHA_UTC": fecha_utc,  # claves nuevas; las anteriores no cambian
            })
    return partidos


# --------------------------------------------------------------------------------------
# Nombres de jugadores: ESPN escribe "Luka Doncic", la NBA "Luka Dončić"
# --------------------------------------------------------------------------------------
_SUFIJOS = {"jr", "sr", "ii", "iii", "iv", "v"}
_TRANSLIT = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "ı": "i", "ß": "ss"})


def normalizar_nombre(nombre) -> str:
    """'Jaren Jackson Jr.' -> 'jaren jackson' ; 'Luka Dončić' -> 'luka doncic'."""
    if not isinstance(nombre, str):
        return ""
    s = unicodedata.normalize("NFKD", nombre.lower().translate(_TRANSLIT))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[.'’`]", "", s)          # "A.J." -> "aj", "O'Neale" -> "oneale"
    s = re.sub(r"[^a-z0-9 ]", " ", s)     # guiones y demás -> espacio
    return " ".join(t for t in s.split() if t not in _SUFIJOS)


def emparejar_lesionados(lesionados, plantilla) -> dict:
    """Relaciona los nombres de ESPN con los de nuestra plantilla.

    Devuelve {nombre_lesionado: nombre_en_plantilla o None}. Prefiere NO emparejar a
    emparejar mal: si hay ambigüedad (dos 'J. Williams') devuelve None.
    """
    indice = {}
    for n in plantilla:
        indice.setdefault(normalizar_nombre(n), n)

    resultado = {}
    for les in lesionados:
        clave = normalizar_nombre(les)
        if clave in indice:                                   # 1) nombre completo
            resultado[les] = indice[clave]
            continue
        partes = clave.split()
        candidatos = []
        if len(partes) >= 2:                                  # 2) inicial + apellido (Nic/Nicolas)
            candidatos = [orig for k, orig in indice.items()
                          if k.split()[-1] == partes[-1] and k[:1] == partes[0][:1]]
        resultado[les] = candidatos[0] if len(candidatos) == 1 else None
    return resultado


# --------------------------------------------------------------------------------------
# Limpieza de los CSV (mezclan filas de NBA.com y de ESPN)
# --------------------------------------------------------------------------------------
def _fusionar_duplicados(df: pd.DataFrame, claves: list) -> pd.DataFrame:
    """Une filas duplicadas columna por columna (primer valor no nulo).

    Orden de prioridad: GAME_ID menor primero. Los IDs de NBA.com (22600xxx) son menores
    que los de ESPN (4019xxxxx), así que la fila de la NBA manda y la de ESPN solo rellena
    lo que falte (p. ej. los puntos por cuarto Q1-Q4).
    """
    orden = df.columns.tolist()
    df = df.assign(_gid=pd.to_numeric(df["GAME_ID"], errors="coerce"))
    df = df.sort_values(claves + ["_gid"], kind="stable")
    df = df.groupby(claves, as_index=False, sort=False).first()
    return df.drop(columns="_gid")[orden]


def _fecha_str(serie: pd.Series) -> pd.Series:
    return pd.to_datetime(serie, format="mixed").dt.strftime("%Y-%m-%d")


def limpiar_equipos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TEAM_ABBREVIATION"] = df["TEAM_ABBREVIATION"].map(norm_abrev)
    df["GAME_DATE"] = _fecha_str(df["GAME_DATE"])
    df["GAME_ID"] = df["GAME_ID"].astype(str)
    df = _fusionar_duplicados(df, ["GAME_DATE", "TEAM_ABBREVIATION"])
    df["TEAM_ID"] = df["TEAM_ABBREVIATION"].map(TEAM_IDS).fillna(df["TEAM_ID"]).astype("int64")
    # Un juego válido tiene exactamente 2 filas (una por equipo)
    n_filas = df.groupby("GAME_ID")["GAME_ID"].transform("size")
    return df[n_filas == 2].sort_values(["GAME_DATE", "GAME_ID", "TEAM_ABBREVIATION"]).reset_index(drop=True)


def limpiar_jugadores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TEAM_ABBREVIATION"] = df["TEAM_ABBREVIATION"].map(norm_abrev)
    df["GAME_DATE"] = _fecha_str(df["GAME_DATE"])
    df["GAME_ID"] = df["GAME_ID"].astype(str)

    # Identidad canónica por nombre normalizado: el mismo jugador llega con un ID y una
    # escritura distintos según la fuente. Gana el par (ID, nombre) más frecuente, que es el de la NBA.
    df["_n"] = df["PLAYER_NAME"].map(normalizar_nombre)
    pares = (df.groupby(["_n", "PLAYER_ID", "PLAYER_NAME"]).size().reset_index(name="_c")
               .sort_values("_c", ascending=False, kind="stable").drop_duplicates("_n").set_index("_n"))
    df["PLAYER_ID"] = df["_n"].map(pares["PLAYER_ID"]).astype("int64")
    df["PLAYER_NAME"] = df["_n"].map(pares["PLAYER_NAME"])
    df = df.drop(columns="_n")

    # Un jugador no juega dos partidos el mismo día
    df = _fusionar_duplicados(df, ["GAME_DATE", "PLAYER_ID"])
    if "TEAM_ID" in df.columns:
        df["TEAM_ID"] = df["TEAM_ABBREVIATION"].map(TEAM_IDS).fillna(df["TEAM_ID"])
    return df.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ABBREVIATION", "PLAYER_NAME"]).reset_index(drop=True)
