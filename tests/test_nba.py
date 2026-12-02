"""Pruebas de los errores corregidos. Ejecutar:  python tests/test_nba.py   (o con pytest)."""
import os
import sys
from datetime import date

import joblib
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import nba_core as core  # noqa: E402
import nba_utils as U  # noqa: E402


def test_normalizar_nombre():
    assert U.normalizar_nombre("Luka Dončić") == U.normalizar_nombre("Luka Doncic") == "luka doncic"
    assert U.normalizar_nombre("Jaren Jackson Jr.") == "jaren jackson"
    assert U.normalizar_nombre("A.J. Green") == "aj green"
    assert U.normalizar_nombre("Karl-Anthony Towns") == "karl anthony towns"


def test_emparejar_acentos_sufijos_y_ambiguedad():
    plantilla = ["Luka Dončić", "Tim Hardaway Jr.", "Bobby Portis Jr.", "Jalen Williams", "Jaylin Williams",
                 "Nicolas Claxton"]
    r = U.emparejar_lesionados(["Luka Doncic", "Tim Hardaway Jr.", "Nic Claxton", "J. Williams", "Nadie Conocido"],
                               plantilla)
    assert r["Luka Doncic"] == "Luka Dončić"          # antes: sin coincidencia (acentos)
    assert r["Tim Hardaway Jr."] == "Tim Hardaway Jr."  # antes: coincidía con "Bobby Portis Jr." (apellido = "Jr.")
    assert r["Nic Claxton"] == "Nicolas Claxton"       # inicial + apellido
    assert r["J. Williams"] is None                    # ambiguo (Jalen/Jaylin): mejor no contar a nadie
    assert r["Nadie Conocido"] is None


def _equipos_mezclados():
    """Dos juegos del mismo día/equipos con IDs de NBA.com y de ESPN, más uno posterior."""
    def fila(gid, tid, ab, fecha, pts, wl, extra=None):
        d = {"GAME_ID": gid, "TEAM_ID": tid, "TEAM_ABBREVIATION": ab, "GAME_DATE": fecha, "WL": wl, "PTS": pts,
             "FGA": 88, "FTA": 20, "OREB": 10, "REB": 42, "TOV": 13, "PLUS_MINUS": 5 if wl == "W" else -5,
             "Q1": None, "Q2": None, "Q3": None, "Q4": None}
        d.update(extra or {})
        return d
    return pd.DataFrame([
        fila(22600001, 1610612747, "LAL", "2026-10-20", 110, "W"), fila(22600001, 1610612744, "GSW", "2026-10-20", 100, "L"),
        # mismo juego del 21 llegado de ESPN: otro GAME_ID, otro TEAM_ID, abreviaturas de ESPN, trae cuartos
        fila(22600009, 1610612747, "LAL", "2026-10-21", 105, "W"), fila(22600009, 1610612744, "GSW", "2026-10-21", 99, "L"),
        fila(401900001, 13, "LAL", "2026-10-21", 105, "W", {"Q1": 30, "Q2": 25, "Q3": 25, "Q4": 25}),
        fila(401900001, 9, "GS", "2026-10-21", 99, "L", {"Q1": 20, "Q2": 25, "Q3": 25, "Q4": 29}),
        fila(401900050, 13, "LAL", "2026-10-30", 90, "L"), fila(401900050, 9, "GS", "2026-10-30", 95, "W"),
    ])


def test_limpiar_equipos_fusiona_fuentes():
    df = U.limpiar_equipos(_equipos_mezclados())
    assert len(df) == 6 and df["GAME_ID"].nunique() == 3
    assert not df.duplicated(["GAME_DATE", "TEAM_ABBREVIATION"]).any()
    assert (df.groupby("TEAM_ABBREVIATION")["TEAM_ID"].nunique() == 1).all()   # 1 TEAM_ID por equipo
    assert set(df["TEAM_ABBREVIATION"]) == {"LAL", "GSW"}                       # "GS" -> "GSW"
    dia21 = df[df["GAME_DATE"] == "2026-10-21"]
    assert set(dia21["GAME_ID"]) == {"22600009"}                                # manda el ID de la NBA
    assert dia21["Q1"].notna().all()                                           # pero conserva los cuartos de ESPN


def test_ultimos_juegos_son_los_mas_recientes_y_hay_corte():
    eq = U.limpiar_equipos(_equipos_mezclados())
    jug = pd.DataFrame({"PLAYER_ID": [1, 1], "PLAYER_NAME": ["A B", "A B"], "TEAM_ABBREVIATION": ["LAL", "LAL"],
                        "GAME_ID": ["22600001", "401900050"], "GAME_DATE": ["2026-10-20", "2026-10-30"],
                        **{c: [5, 5] for c in ["PTS", "FGM", "FGA", "FG3M", "FTM", "FTA", "OREB", "DREB", "REB",
                                               "STL", "AST", "BLK", "PF", "TOV"]}})
    d = core.preparar_datos(eq, jug)                       # sin corte: usa todo
    assert d.ultima_fecha["LAL"] == pd.Timestamp("2026-10-30")
    d = core.preparar_datos(eq, jug, fecha_corte="2026-10-30")   # el juego del 30 no cuenta (aún no se juega)
    assert d.ultima_fecha["LAL"] == pd.Timestamp("2026-10-21") and d.datos_hasta == pd.Timestamp("2026-10-21")


def test_temporada_de():
    assert U.temporada_de(date(2026, 11, 30)) == "2026-27"
    assert U.temporada_de(date(2027, 3, 1)) == "2026-27"


def test_prediccion_con_datos_reales():
    csv_eq, csv_jug = os.path.join(RAIZ, "cache_equipos.csv"), os.path.join(RAIZ, "cache_jugadores.csv")
    if not (os.path.exists(csv_eq) and os.path.exists(csv_jug)):
        return
    datos = core.preparar_datos(U.limpiar_equipos(pd.read_csv(csv_eq)), U.limpiar_jugadores(pd.read_csv(csv_jug)),
                                "2099-01-01")
    paquete = joblib.load(os.path.join(RAIZ, "modelo_nba_v3.pkl"))
    p, d_loc, d_vis, marc = core.calcular_probabilidad(paquete, datos, "BOS", "LAL", [], ["Jugador Inexistente"], "2099-01-01")
    assert 0.0 < p < 1.0
    assert marc["BAJAS_SIN_EMPAREJAR"] == ["Jugador Inexistente"]
    estrella = datos.plantilla("BOS").index[0]
    p2, *_ = core.calcular_probabilidad(paquete, datos, "BOS", "LAL", [estrella], [], "2099-01-01")
    assert p2 < p                                           # perder a su mejor jugador baja la probabilidad


if __name__ == "__main__":
    fallos = 0
    for nombre, fn in sorted(globals().items()):
        if nombre.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"OK    {nombre}")
            except Exception as e:  # noqa: BLE001
                fallos += 1
                print(f"FALLA {nombre}: {type(e).__name__}: {e}")
    sys.exit(1 if fallos else 0)
