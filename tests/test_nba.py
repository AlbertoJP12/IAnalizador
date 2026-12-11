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
    paquete = joblib.load(os.path.join(RAIZ, "modelo_nba_v4.pkl"))   # el modelo que usa la app
    p, d_loc, d_vis, marc = core.calcular_probabilidad(paquete, datos, "BOS", "LAL", [], ["Jugador Inexistente"], "2099-01-01")
    assert 0.0 < p < 1.0
    assert marc["BAJAS_SIN_EMPAREJAR"] == ["Jugador Inexistente"]
    estrella = datos.plantilla("BOS").index[0]
    p2, *_ = core.calcular_probabilidad(paquete, datos, "BOS", "LAL", [estrella], [], "2099-01-01")
    assert p2 < p                                           # perder a su mejor jugador baja la probabilidad


def _omitir(motivo):
    try:
        import pytest
        pytest.skip(motivo)
    except ImportError:
        raise _Omitida(motivo)


class _Omitida(Exception):
    pass


def test_matchup_vacio_no_se_cuenta_como_visitante():
    """Un juego sin MATCHUP no se sabe quién fue local: no entra al Elo ni a los splits."""
    eq = U.limpiar_equipos(_equipos_mezclados())
    mu = {("22600001", "LAL"): "LAL vs. GSW", ("22600001", "GSW"): "GSW @ LAL",
          ("401900050", "LAL"): "LAL vs. GSW", ("401900050", "GSW"): "GSW @ LAL"}   # el del 21 queda sin MATCHUP
    eq["MATCHUP"] = [mu.get((g, t)) for g, t in zip(eq["GAME_ID"], eq["TEAM_ABBREVIATION"])]
    cols = ["PTS", "FGM", "FGA", "FG3M", "FTM", "FTA", "OREB", "DREB", "REB", "STL", "AST", "BLK", "PF", "TOV"]
    jug = pd.DataFrame({"PLAYER_ID": [1, 1], "PLAYER_NAME": ["A B", "A B"], "TEAM_ABBREVIATION": ["LAL", "LAL"],
                        "GAME_ID": ["22600001", "401900050"], "GAME_DATE": ["2026-10-20", "2026-10-30"],
                        **{c: [5, 5] for c in cols}})
    d = core.preparar_datos(eq, jug)
    assert len(d.partidos_elo) == 2
    assert "LAL" not in d.net_split_vis.index


def test_matchups_de_construye_local_y_visitante():
    import actualizar_nube as A
    comp = lambda ab, ha: {"team": {"abbreviation": ab}, "homeAway": ha}  # noqa: E731
    original = A.scoreboard
    A.scoreboard = lambda f: {"events": [{"competitions": [{"status": {"type": {"completed": True}},
                              "competitors": [comp("GS", "away"), comp("LAL", "home")]}]}]}
    try:
        assert A.matchups_de("2026-11-30") == {("2026-11-30", "GSW"): "GSW @ LAL",
                                               ("2026-11-30", "LAL"): "LAL vs. GSW"}
    finally:
        A.scoreboard = original


def test_paridad_entrenamiento_vs_app():
    """La app (nba_core) debe calcular las MISMAS features que entrenar_modelo.py con los mismos datos.

    Usa datos_historicos/ (no está en git): solo corre en tu PC, que es donde se reentrena.
    No compara FUERZA_ACTIVA/IMPACTO_BAJAS: al entrenar se usa el historial de la temporada anterior y
    la app no lo tiene, así que difieren a propósito. Por lo mismo, las ventanas de 15 juegos y los
    splits solo se comparan cuando el equipo ya lleva 15 juegos (10 en esa condición) esta temporada.
    """
    import types
    hist = os.path.join(RAIZ, "datos_historicos")
    try:
        import nba_api  # noqa: F401
    except ImportError:     # entrenar_modelo lo importa, pero aquí no se descarga nada
        for n in ["nba_api", "nba_api.stats", "nba_api.stats.endpoints"]:
            sys.modules.setdefault(n, types.ModuleType(n))
        sys.modules["nba_api.stats.endpoints"].leaguegamelog = None
        sys.modules["nba_api.stats.endpoints"].playergamelogs = None
    import entrenar_modelo as E

    rutas = [(os.path.join(hist, f"equipos_{t}.csv"), os.path.join(hist, f"jugadores_{t}.csv")) for t in E.TEMPORADAS]
    if not all(os.path.exists(a) and os.path.exists(b) for a, b in rutas):
        _omitir("sin datos_historicos/")
    eqs, jgs = [], []
    for t, (a, b) in zip(E.TEMPORADAS, rutas):
        eqs.append(pd.read_csv(a).assign(SEASON=t))
        jgs.append(pd.read_csv(b).assign(SEASON=t))
    partidos, elo_ini = E.construir_dataset(pd.concat(eqs, ignore_index=True), pd.concat(jgs, ignore_index=True))

    paquete = joblib.load(os.path.join(RAIZ, "modelo_nba_v4.pkl"))
    feats = paquete["features"]
    assert list(E.FEATURES_V4) == list(feats), "entrenar_modelo.py y el .pkl no tienen las mismas features"
    for k, v in elo_ini.items():
        assert abs(float(paquete["elo_inicio_temporada"][k]) - float(v)) < 1e-6, f"Elo inicial distinto en {k}"

    actual = partidos[partidos["SEASON"] == E.TEMPORADAS[-1]].dropna(subset=feats).copy()
    actual["FECHA"] = actual["GAME_DATE"].dt.strftime("%Y-%m-%d")
    fechas = sorted(actual["FECHA"].unique())[-10:]          # últimos 10 días: suficiente y rápido

    eq, jg = U.limpiar_equipos(eqs[-1]), U.limpiar_jugadores(jgs[-1])   # mismos datos que el entrenamiento
    eq_d = eq.assign(D=pd.to_datetime(eq["GAME_DATE"]))

    def previos(t, f, local=None):
        g = eq_d[(eq_d["TEAM_ABBREVIATION"] == t) & (eq_d["D"] < pd.Timestamp(f))]
        if local is not None:
            g = g[g["MATCHUP"].str.contains(r"vs\." if local else "@")]
        return len(g)

    class Espia:
        def predict_proba(self, X):
            self.X = X
            return paquete["modelo"].predict_proba(X)

    exactas = ["ELO_LOC", "ELO_VIS", "DIF_ELO", "DIAS_DESCANSO_LOC", "DIAS_DESCANSO_VIS",
               "ES_B2B_LOC", "ES_B2B_VIS", "DIF_DESCANSO"]
    de_15 = ["OFF_RTG_15_LOC", "DEF_RTG_15_LOC", "OFF_RTG_15_VIS", "DEF_RTG_15_VIS",
             "DIF_NET_RTG_15", "DIF_NET_RTG_5", "DIF_TS_15", "DIF_WIN_15"]
    revisados = 0
    for f in fechas:
        datos = core.preparar_datos(eq, jg, f)
        for r in actual[actual["FECHA"] == f].itertuples():
            loc, vis = r.TEAM_ABBREVIATION_LOC, r.TEAM_ABBREVIATION_VIS
            espia = Espia()
            core.calcular_probabilidad({**paquete, "modelo": espia}, datos, loc, vis, [], [], f)
            app = espia.X.iloc[0]
            comparar = list(exactas)
            if min(previos(loc, f), previos(vis, f)) >= 15:
                comparar += de_15
            if previos(loc, f, True) >= 10 and previos(vis, f, False) >= 10:
                comparar.append("DIF_SPLIT_NET_10")
            for c in comparar:
                assert abs(float(app[c]) - float(getattr(r, c))) < 1e-6, \
                    f"{f} {vis}@{loc}: {c} app={app[c]} entrenamiento={getattr(r, c)}"
            revisados += 1
    assert revisados > 0


if __name__ == "__main__":
    fallos = 0
    for nombre, fn in sorted(globals().items()):
        if nombre.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"OK    {nombre}")
            except _Omitida as e:
                print(f"OMIT  {nombre}: {e}")
            except BaseException as e:  # noqa: BLE001
                if type(e).__name__ == "Skipped":       # pytest.skip
                    print(f"OMIT  {nombre}: {e}")
                    continue
                fallos += 1
                print(f"FALLA {nombre}: {type(e).__name__}: {e}")
    sys.exit(1 if fallos else 0)


def test_ventana_registro_automatico():
    from datetime import datetime, timedelta, timezone
    from registrar_automatico import debe_registrar
    ahora = datetime(2026, 12, 11, 23, 0, tzinfo=timezone.utc)

    def juego(mins, estado="pre", fin=False):
        return {"FECHA_UTC": ahora + timedelta(minutes=mins), "ESTADO": estado, "FINALIZADO": fin}

    assert debe_registrar(juego(30), ahora)[0]
    assert debe_registrar(juego(75), ahora)[0]
    assert debe_registrar(juego(0), ahora)[0]
    assert not debe_registrar(juego(76), ahora)[0]
    assert not debe_registrar(juego(-1), ahora)[0]
    assert not debe_registrar(juego(30, "in"), ahora)[0]
    assert not debe_registrar(juego(30, "post", True), ahora)[0]
    assert not debe_registrar({"ESTADO": "pre", "FINALIZADO": False}, ahora)[0]   # sin hora
    assert debe_registrar(juego(600), ahora, forzar=True)[0]
    assert not debe_registrar(juego(30, "in"), ahora, forzar=True)[0]
