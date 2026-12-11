"""Registro pre-partido de pronósticos en Neon, pensado para GitHub Actions (sin Streamlit).

Usa las mismas funciones que app_nba.py: nba_utils, nba_core, modelo_nba_v4.pkl y los CSV del repo.
Uso: python registrar_automatico.py [--forzar] [--dry-run]
"""
import argparse
import os
import re
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

import nba_core as core
from nba_utils import (SQL_COLUMNAS_NUEVAS, SQL_CREAR_TABLA, SQL_UPSERT, bajas_espn, cartelera_espn,
                       limpiar_equipos, limpiar_jugadores)

CARPETA = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_MODELO = os.path.join(CARPETA, "modelo_nba_v4.pkl")
TZ_MX = ZoneInfo("America/Mexico_City")
VERSION_MODELO = (re.search(r"_(v\d+)", os.path.basename(ARCHIVO_MODELO)) or [None, "v4"])[1]
VENTANA_MAX_MIN = 75
COLS_JUG = {"PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "PTS",
            "FGM", "FGA", "FG3M", "FTM", "FTA", "OREB", "DREB", "REB", "STL", "AST", "BLK", "PF", "TOV"}


def minutos_para_inicio(partido: dict, ahora_utc: datetime):
    f = partido.get("FECHA_UTC")
    return None if f is None else (f - ahora_utc).total_seconds() / 60


def debe_registrar(partido: dict, ahora_utc: datetime, forzar: bool = False) -> tuple:
    """(registrar, motivo). Solo partidos en estado 'pre' y a 0-75 min de empezar (o cualquiera 'pre' con forzar)."""
    if partido.get("FINALIZADO") or partido.get("ESTADO") != "pre":
        return False, f"estado {partido.get('ESTADO')}"
    if forzar:
        return True, "forzado"
    mins = minutos_para_inicio(partido, ahora_utc)
    if mins is None:
        return False, "sin hora de inicio"
    if 0 <= mins <= VENTANA_MAX_MIN:
        return True, f"faltan {mins:.0f} min"
    return False, f"fuera de ventana ({mins:.0f} min)"


def cargar_datos(fecha_str: str):
    log_eq = limpiar_equipos(pd.read_csv(os.path.join(CARPETA, "cache_equipos.csv")))
    log_jug = limpiar_jugadores(pd.read_csv(os.path.join(CARPETA, "cache_jugadores.csv"),
                                            usecols=lambda c: c in COLS_JUG))
    return core.preparar_datos(log_eq, log_jug, fecha_str)


def calcular_filas(juegos: list, fecha_str: str, hora: str) -> list:
    datos = cargar_datos(fecha_str)
    paquete = joblib.load(ARCHIVO_MODELO)
    bajas = bajas_espn(True)
    filas = []
    for j in juegos:
        loc, vis = j["LOCAL"], j["VISITANTE"]
        if loc not in datos.stats_eq.index or vis not in datos.stats_eq.index:
            print(f"  - {vis}@{loc}: sin estadísticas, se omite")
            continue
        b_loc, b_vis = bajas.get(loc, []), bajas.get(vis, [])
        prob_loc = core.calcular_probabilidad(paquete, datos, loc, vis, b_loc, b_vis, fecha_str)[0]
        prob_vis = 1 - prob_loc
        filas.append((str(j["GAME_ID"]), fecha_str, loc, vis, round(prob_loc, 4), round(prob_vis, 4),
                      loc if prob_loc >= 0.5 else vis, round(max(prob_loc, prob_vis), 4),
                      ", ".join(b_loc) if b_loc else "Ninguna", ", ".join(b_vis) if b_vis else "Ninguna",
                      hora, VERSION_MODELO))
    return filas


def calificar_pendientes(cur, hoy: str, dry_run: bool) -> int:
    """Igual que el botón de la Bitácora: fija GANADOR_REAL y ACERTO de los juegos ya terminados."""
    cur.execute("SELECT game_id, fecha, pick_ia FROM pronosticos_nba WHERE ganador_real IS NULL;")
    pendientes = cur.fetchall()
    ganadores = {}
    for f in sorted({p[1] for p in pendientes if p[1] <= hoy}):
        try:
            for p in cartelera_espn(f):
                if p["GANADOR_REAL"]:
                    ganadores[p["GAME_ID"]] = p["GANADOR_REAL"]
        except Exception as e:
            print(f"  ! No se pudo consultar ESPN para {f}: {e}")
    filas = [(ganadores[g], int(pick == ganadores[g]), g) for g, _, pick in pendientes if g in ganadores]
    if filas and not dry_run:
        cur.executemany("UPDATE pronosticos_nba SET ganador_real = %s, acerto = %s "
                        "WHERE game_id = %s AND ganador_real IS NULL;", filas)
    return len(filas)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forzar", action="store_true", help="ignora la ventana de minutos (todos los 'pre' del día)")
    ap.add_argument("--dry-run", action="store_true", help="imprime qué haría sin escribir en Neon")
    args = ap.parse_args(argv)

    url = os.environ.get("DATABASE_URL")
    if not url:
        print("ERROR: falta la variable de entorno DATABASE_URL.", file=sys.stderr)
        return 1

    ahora_utc = datetime.now(timezone.utc)
    ahora_mx = ahora_utc.astimezone(TZ_MX)
    hoy = ahora_mx.strftime("%Y-%m-%d")
    hora = ahora_mx.strftime("%Y-%m-%d %H:%M")
    # Tras medianoche CDMX aún hay juegos de la jornada anterior: se revisan ambas fechas
    fechas = [hoy] if ahora_mx.hour >= 12 else [(ahora_mx - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), hoy]

    elegidos = {}
    for f in fechas:
        juegos = cartelera_espn(f)
        print(f"Cartelera {f}: {len(juegos)} partidos")
        for j in juegos:
            ok, motivo = debe_registrar(j, ahora_utc, args.forzar)
            print(f"  {'✔' if ok else '·'} {j['VISITANTE']}@{j['LOCAL']}: {motivo}")
            if ok:
                elegidos.setdefault(f, []).append(j)

    import psycopg2  # import tardío: las pruebas no necesitan el driver
    conn = psycopg2.connect(url, connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute(SQL_CREAR_TABLA)
            for sql in SQL_COLUMNAS_NUEVAS:
                cur.execute(sql)
            n = 0
            for f, juegos in elegidos.items():
                filas = calcular_filas(juegos, f, hora)
                if filas and not args.dry_run:
                    cur.executemany(SQL_UPSERT, filas)
                n += len(filas)
            print(f"Pronósticos {'(dry-run, no guardados)' if args.dry_run else 'guardados/actualizados'}: {n}")
            califs = calificar_pendientes(cur, hoy, args.dry_run)
            print(f"Resultados oficiales {'por actualizar' if args.dry_run else 'actualizados'}: {califs}")
        if args.dry_run:
            conn.rollback()
        else:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
