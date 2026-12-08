# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Silver: games
# MAGIC Port of `cleaning_games.py`. Inputs: `bronze_games`, `silver_teams_history`. Output: `silver_games`.
# MAGIC
# MAGIC The pandas script built its team reference from the raw `TeamHistories.csv`; here it uses
# MAGIC `silver_teams_history` (same NBA-only filter, same "latest name per team" rule).

# COMMAND ----------
import re
from functools import reduce
from pyspark.sql import functions as F
from pyspark.sql import DataFrame, Window

CATALOG = "workspace"
SCHEMA  = "nba_statistics"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

def tbl(name: str) -> str:
    return f"{CATALOG}.{SCHEMA}.{name}"

def save(df: DataFrame, name: str) -> None:
    (df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl(name)))

def try_cast(col: str, dtype: str):
    """ANSI-safe cast: bad text becomes NULL instead of raising (like pd.to_numeric(errors='coerce'))."""
    return F.expr(f"try_cast(`{col}` as {dtype})")

def to_long(col: str):
    return try_cast(col, "double").cast("long")

def is_true(cond):
    """pandas treats NaN as False in boolean masks; Spark gives NULL -> coalesce to False"""
    return F.coalesce(cond, F.lit(False))

def lookup(col, mapping: dict):
    """dict lookup as a CASE WHEN chain (safe under ANSI mode, unlike map[key] on a missing key)"""
    col = F.col(col) if isinstance(col, str) else col
    items = list(mapping.items())
    expr = F.when(col == items[0][0], F.lit(items[0][1]))
    for k, v in items[1:]:
        expr = expr.when(col == k, F.lit(v))
    return expr

def join_name(city, name):
    """city + ' ' + name, NULL if either is NULL (pandas string concat semantics)"""
    return F.when(city.isNotNull() & name.isNotNull(), F.trim(F.concat_ws(" ", city, name)))

def norm_label_expr(col: str):
    s = F.trim(F.regexp_replace(F.col(col), r"\s+", " "))
    s = F.regexp_replace(s, r"^(East|West)\s*-\s*", "$1 ")
    s = F.regexp_replace(s, r"Conf\.", "Conference")
    s = F.regexp_replace(s, r"^[ -]+|[ -]+$", "")
    return F.when(s == "", F.lit(None)).otherwise(s)

c = F.col

# Keep the extra audit columns (dq_flag, arena_imputed, season, season_label). The pandas script
# computed them but dropped them in the final select.
KEEP_AUDIT_COLUMNS = True

# COMMAND ----------
# ---------- constants (same as the pandas script) ----------
CITY_MAP = {"LA": "Los Angeles", "Ft. Wayne Zollner": "Fort Wayne"}
FILL_ARENA_NAME_BY_TEAM = True

ARENA_TEAMS_NAME = {
    "Spurs": "Frost Bank Center", "Knicks": "Madison Square Garden", "Thunder": "Paycom Center",
    "Cavaliers": "Rocket Mortgage FieldHouse", "Pistons": "Little Caesars Arena",
    "Timberwolves": "Target Center", "Lakers": "Crypto.com Arena", "76ers": "Wells Fargo Center",
    "Celtics": "TD Garden", "Rockets": "Toyota Center", "Raptors": "Scotiabank Arena",
    "Magic": "Kia Center", "Hawks": "State Farm Arena", "Nuggets": "Ball Arena",
    "Suns": "Footprint Center", "Trail Blazers": "Moda Center", "Clippers": "Intuit Dome",
    "Hornets": "Spectrum Center", "Mavericks": "American Airlines Center",
    "Pacers": "Gainbridge Fieldhouse", "Heat": "Kaseya Center", "Kings": "Golden 1 Center",
    "Jazz": "Delta Center", "Bulls": "United Center", "Bucks": "Fiserv Forum",
    "Wizards": "Capital One Arena", "Warriors": "Chase Center", "Nets": "Barclays Center",
    "Pelicans": "Smoothie King Center", "Grizzlies": "FedExForum", "Bobcats": "Spectrum Center",
    "SuperSonics": "KeyArena", "Bullets": "Capital Centre", "Braves": "Buffalo Memorial Auditorium",
    "Royals": "Cincinnati Gardens", "Nationals": "Onondaga War Memorial",
    "Zephyrs": "Chicago Coliseum", "Packers": "Chicago Amphitheater",
    "Blackhawks": "Wharton Field House", "Stripes": "Exhibition Team", "Stars": "Exhibition Team",
    "Team Melo": "All-Star Exhibition", "Team T-Mac": "All-Star Exhibition",
}
CITY_STATE_MAP = {
    "San Antonio": "TX", "New York": "NY", "Oklahoma City": "OK", "Cleveland": "OH", "Detroit": "MI",
    "Minneapolis": "MN", "Los Angeles": "CA", "Philadelphia": "PA", "Boston": "MA", "Houston": "TX",
    "Toronto": "ON", "Orlando": "FL", "Atlanta": "GA", "Denver": "CO", "Phoenix": "AZ",
    "Portland": "OR", "Charlotte": "NC", "Dallas": "TX", "Indianapolis": "IN", "Miami": "FL",
    "Sacramento": "CA", "Salt Lake City": "UT", "Chicago": "IL", "Milwaukee": "WI",
    "Washington": "DC", "San Francisco": "CA", "Brooklyn": "NY", "New Orleans": "LA",
    "Memphis": "TN", "Seattle": "WA", "Vancouver": "BC", "Buffalo": "NY", "Cincinnati": "OH",
    "Baltimore": "MD", "St. Louis": "MO", "Syracuse": "NY", "Rochester": "NY", "Fort Wayne": "IN",
    "Moline": "IL", "Golden State": "CA", "Indiana": "IN", "Utah": "UT", "Minnesota": "MN",
    "New Jersey": "NJ", "Kansas City": "MO", "Kansas City-Omaha": "MO", "San Diego": "CA",
    "Capital": "MD", "Tri-Cities": "IL",
}
COLUMNS_NAME_MAP = {
    "gameId": "game_id", "gameDateTimeEst": "game_date",
    "hometeamCity": "home_team_city", "hometeamName": "home_team_name", "hometeamId": "home_team_id",
    "awayteamCity": "away_team_city", "awayteamName": "away_team_name", "awayteamId": "away_team_id",
    "homeScore": "home_team_score", "awayScore": "away_team_score",
    "winner": "winner_team_id", "gameType": "game_type",
    "arenaName": "arena_name", "arenaCity": "arena_city", "arenaState": "arena_state",
    "winnerTeam": "winner_team_name", "gameLabel": "game_label", "seriesGameNumber": "series_game_number",
}
FINAL_COLUMNS = [
    "game_id", "game_date",
    "home_team_id", "home_team_name", "home_team_name_at_time", "home_team_city",
    "away_team_id", "away_team_name", "away_team_name_at_time", "away_team_city",
    "home_team_score", "away_team_score", "winner_team_id", "winner_team_name",
    "game_type", "game_label", "series_game_number", "attendance",
    "arena_name", "arena_city", "arena_state",
]
AUDIT_COLUMNS = ["season", "season_label", "dq_flag", "arena_imputed"]
CUP_LABELS = {"NBA Emirates Cup": "NBA Cup", "Emirates NBA Cup": "NBA Cup"}
ATTENDANCE_CHECK_ABOVE = 30000

# COMMAND ----------
# ---------- load, dedupe, types ----------
g = (spark.table(tbl("bronze_games"))
     .dropDuplicates(["gameId"])
     .drop("gameSubtype", "gameSubLabel", "arenaId", "officials", "gameDate"))

g = (g
     .withColumn("gameId", to_long("gameId"))
     .withColumn("hometeamId", to_long("hometeamId"))
     .withColumn("awayteamId", to_long("awayteamId"))
     .withColumn("winner", to_long("winner"))
     .withColumn("homeScore", try_cast("homeScore", "double"))
     .withColumn("awayScore", try_cast("awayScore", "double"))
     .withColumn("attendance", try_cast("attendance", "double")))

# ---------- date: keep games from 1949-07-01 on ----------
g = (g.withColumn("gameDateTimeEst", try_cast("gameDateTimeEst", "timestamp"))
       .filter(c("gameDateTimeEst") >= F.lit("1949-07-01").cast("timestamp"))
       .withColumn("gameDateTimeEst", F.to_date("gameDateTimeEst")))

# ---------- attendance, game type, labels ----------
g = (g
     .withColumn("attendance", F.when(c("attendance") == 0, F.lit(None)).otherwise(F.round(c("attendance"))).cast("int"))
     .withColumn("gameType", F.trim(c("gameType")))
     .replace(CUP_LABELS, subset=["gameType"])
     .withColumn("gameLabel", norm_label_expr("gameLabel")))

digits = F.regexp_extract(c("seriesGameNumber").cast("string"), r"(\d+)", 1)
series_num = F.when(digits != "", digits.cast("int"))
g = g.withColumn("seriesGameNumber", F.when(series_num == 0, F.lit(None)).otherwise(series_num))

for col in ["arenaName", "arenaCity", "arenaState"]:
    g = g.withColumn(col, F.when(F.trim(c(col)) == "", F.lit(None)).otherwise(F.trim(c(col))))

# COMMAND ----------
# ---------- normalize_values: city names, "name at the time", current team names ----------
g = g.withColumn("_home_nick", F.trim(c("hometeamName")))
for side in ["home", "away"]:
    g = g.withColumn(f"{side}teamCity", F.trim(c(f"{side}teamCity")))
g = g.replace(CITY_MAP, subset=["hometeamCity", "awayteamCity"])

for side in ["home", "away"]:
    g = g.withColumn(f"{side}_team_name_at_time",
                     join_name(c(f"{side}teamCity"), F.trim(c(f"{side}teamName"))))

ref = (spark.table(tbl("silver_teams_history"))
       .select(c("team_id").cast("long").alias("team_id"), c("team_name").alias("current_name"))
       .dropDuplicates(["team_id"]))

# inner joins on home/away = filter_non_nba_games (both teams must be known NBA teams)
g = (g
     .join(F.broadcast(ref.select(c("team_id").alias("hometeamId"), c("current_name").alias("_home_current"))),
           "hometeamId", "inner")
     .join(F.broadcast(ref.select(c("team_id").alias("awayteamId"), c("current_name").alias("_away_current"))),
           "awayteamId", "inner")
     .join(F.broadcast(ref.select(c("team_id").alias("winner"), c("current_name").alias("winnerTeam"))),
           "winner", "left")
     .withColumn("hometeamName", c("_home_current"))
     .withColumn("awayteamName", c("_away_current"))
     .drop("_home_current", "_away_current"))

# COMMAND ----------
# ---------- fill_arena ----------
had_name, had_city, had_state = (c("arenaName").isNull(), c("arenaCity").isNull(), c("arenaState").isNull())
g = g.withColumn("arenaCity", F.coalesce(c("arenaCity"), c("hometeamCity")))
if FILL_ARENA_NAME_BY_TEAM:
    g = g.withColumn("arenaName", F.coalesce(c("arenaName"), lookup("_home_nick", ARENA_TEAMS_NAME)))
g = g.withColumn("arenaState", F.coalesce(c("arenaState"), lookup("hometeamCity", CITY_STATE_MAP)))
g = g.withColumn("arena_imputed",
                 (had_name & c("arenaName").isNotNull())
                 | (had_city & c("arenaCity").isNotNull())
                 | (had_state & c("arenaState").isNotNull()))

# ---------- add_season (defined in the pandas script but never called; kept as an audit column) ----------
ids = F.lpad(c("gameId").cast("string"), 8, "0")
yy = F.substring(ids, 2, 2).cast("int")
season = F.when(yy >= 46, 1900 + yy).otherwise(2000 + yy)
g = (g.withColumn("season", season)
      .withColumn("season_label",
                  F.concat(c("season").cast("string"), F.lit("-"),
                           F.lpad(((c("season") + 1) % 100).cast("string"), 2, "0"))))

# ---------- fix_scores ----------
zero = is_true((c("homeScore") == 0) & (c("awayScore") == 0))
tie = is_true(c("homeScore") == c("awayScore")) & ~zero
flags = F.concat_ws(";",
                    F.when(zero, F.lit("score_missing_0_0")),
                    F.when(tie, F.lit("tied_score_with_winner")),
                    F.when(c("attendance") > ATTENDANCE_CHECK_ABOVE, F.lit("attendance_gt_30000")))
g = (g
     .withColumn("homeScore", F.when(zero | tie, F.lit(None)).otherwise(c("homeScore")).cast("int"))
     .withColumn("awayScore", F.when(zero | tie, F.lit(None)).otherwise(c("awayScore")).cast("int"))
     .withColumn("dq_flag", F.when(flags == "", F.lit(None)).otherwise(flags)))

# COMMAND ----------
# ---------- rename + finalize ----------
for old, new in COLUMNS_NAME_MAP.items():
    g = g.withColumnRenamed(old, new)

cols = FINAL_COLUMNS + (AUDIT_COLUMNS if KEEP_AUDIT_COLUMNS else [])
g = g.select(*cols)
save(g, "silver_games")

# COMMAND ----------
print("silver_games rows:", spark.table(tbl("silver_games")).count())
display(spark.table(tbl("silver_games")).orderBy("game_date", "game_id").limit(10))