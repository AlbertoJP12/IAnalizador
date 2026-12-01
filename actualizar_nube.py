import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, playergamelogs

print("Descargando datos actualizados de la temporada 2026-27...")
log_eq = leaguegamelog.LeagueGameLog(season="2026-27", season_type_all_star="Regular Season").get_data_frames()[0]
time.sleep(1.5)
log_jug = playergamelogs.PlayerGameLogs(season_nullable="2026-27", season_type_nullable="Regular Season").get_data_frames()[0]

log_eq.to_csv("cache_equipos.csv", index=False)
log_jug.to_csv("cache_jugadores.csv", index=False)
print("✅ Archivos 'cache_equipos.csv' y 'cache_jugadores.csv' listos para subir a GitHub.")