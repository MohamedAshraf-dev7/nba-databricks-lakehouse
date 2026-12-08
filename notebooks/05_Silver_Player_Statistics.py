# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Silver: player statistics
# MAGIC Port of `cleaning_player_statistics.py`.
# MAGIC Inputs: `bronze_player_statistics`, `silver_players`, `silver_games`. Output: `silver_player_statistics`.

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
    (df.write.mode("overwrite")
       .option("overwriteSchema", "true")
       .saveAsTable(tbl(name)))

def try_cast(col: str, dtype: str):
    """Serverless runs with ANSI mode on, so a plain cast() of bad text raises an error.
    try_cast returns NULL instead - the same behaviour as pd.to_numeric(errors='coerce')."""
    return F.expr(f"try_cast(`{col}` as {dtype})")

# COMMAND ----------
# ---------- constants (same as the pandas script) ----------
EXCLUDED_CITIES = [
    "East NBA All Stars", "Panathinaikos", "Moscow", "Zalgiris Kaunas", "China", "Tel Aviv",
    "Barcelona", "Athens", "Milano", "Vitoria", "Istanbul", "West NBA All Stars",
    "Madrid", "Bilbao", "Haifa", "South East Melbourne", "Adelaide",
    "Buenos Aires", "Sydney", "Brisbane", "Guangzhou", "Melbourne",
    "Beijing", "Perth", "New Zealand", "Team", "Hapoel",
    "SESI/Franca", "Ra'anana", "All-Star",
    "Cairns", "Ratiopharm", "Flamengo", "Berlin", "Shanghai",
]
CITY_NAME_MAP = {"LA": "Los Angeles", "Ft. Wayne Zollner": "Fort Wayne"}
GAME_TYPE_MAP = {
    "Pre Season": "Preseason",
    "Emirates NBA Cup": "NBA Cup",
    "NBA Emirates Cup": "NBA Cup",
    "in-season-knockout": "NBA Cup",
}
COLUMN_RENAME_MAP = {
    "personId": "player_id", "gameId": "game_id", "gameDateTimeEst": "game_date",
    "playerteamCity": "player_team_city", "playerteamName": "player_team_name",
    "opponentteamCity": "opponent_team_city", "opponentteamName": "opponent_team_name",
    "gameType": "game_type", "gameLabel": "game_label", "gameSubLabel": "game_sub_label",
    "seriesGameNumber": "series_game_number", "startingPosition": "starting_position",
    "numMinutes": "played_minutes",
    "fieldGoalsAttempted": "field_goals_attempted", "fieldGoalsMade": "field_goals_made",
    "fieldGoalsPercentage": "field_goals_percentage",
    "threePointersAttempted": "three_points_attempted", "threePointersMade": "three_points_made",
    "threePointersPercentage": "three_points_percentage",
    "freeThrowsAttempted": "free_throws_attempted", "freeThrowsMade": "free_throws_made",
    "freeThrowsPercentage": "free_throws_percentage",
    "reboundsDefensive": "rebounds_defensive", "reboundsOffensive": "rebounds_offensive",
    "reboundsTotal": "total_rebounds", "foulsPersonal": "personal_fouls",
    "plusMinusPoints": "plus_minus_points",
}
FINAL_COLUMNS = [
    "player_id", "game_id", "season", "game_date", "player_name",
    "player_team_id", "player_team_name", "player_team_city",
    "opponent_team_id", "opponent_team_name", "opponent_team_city",
    "game_type", "game_label", "game_sub_label", "series_game_number", "win", "home",
    "starting_position", "is_starter",
    "played_minutes", "points", "assists", "blocks", "steals", "turnovers", "plus_minus_points",
    "field_goals_attempted", "field_goals_made", "field_goals_percentage",
    "three_points_attempted", "three_points_made", "three_points_percentage",
    "free_throws_attempted", "free_throws_made", "free_throws_percentage",
    "rebounds_defensive", "rebounds_offensive", "total_rebounds", "personal_fouls",
]
PLAYER_ID_FIXES = {162777: 1627777}
ACTIVITY_COLUMNS = ["points", "assists", "blocks", "steals", "fieldGoalsAttempted",
                    "reboundsTotal", "foulsPersonal", "turnovers"]
STAT_TRACKED_FROM = {
    "blocks": 1973, "steals": 1973, "rebounds_offensive": 1973, "rebounds_defensive": 1973,
    "turnovers": 1977,
    "three_points_attempted": 1979, "three_points_made": 1979, "three_points_percentage": 1979,
    "plus_minus_points": 1996,
}
STARTERS_TRACKED_FROM = 1996
MAX_PLAUSIBLE_MINUTES = 70

# columns that are numbers in the raw file (everything is a string in bronze)
RAW_NUMERIC = [
    "points", "assists", "blocks", "steals", "turnovers",
    "fieldGoalsAttempted", "fieldGoalsMade", "fieldGoalsPercentage",
    "threePointersAttempted", "threePointersMade", "threePointersPercentage",
    "freeThrowsAttempted", "freeThrowsMade", "freeThrowsPercentage",
    "reboundsDefensive", "reboundsOffensive", "reboundsTotal",
    "foulsPersonal", "plusMinusPoints", "win", "home",
]
# columns written as whole numbers in the final table
INT_COLUMNS = [
    "points", "assists", "blocks", "steals", "turnovers", "plus_minus_points",
    "field_goals_attempted", "field_goals_made", "three_points_attempted", "three_points_made",
    "free_throws_attempted", "free_throws_made", "rebounds_defensive", "rebounds_offensive",
    "total_rebounds", "personal_fouls", "win", "home", "series_game_number", "season",
]

# COMMAND ----------
# ---------- step 1: drop columns + fix dtypes ----------
ps = spark.table(tbl("bronze_player_statistics")).drop("opponentteamId", "playerteamId")

for c in RAW_NUMERIC:
    ps = ps.withColumn(c, try_cast(c, "double"))

pid = try_cast("personId", "double").cast("long")
for wrong, right in PLAYER_ID_FIXES.items():
    pid = F.when(pid == wrong, F.lit(right)).otherwise(pid)

ps = (ps
      .withColumn("personId", pid)
      .dropna(subset=["personId"])
      .withColumn("gameId", try_cast("gameId", "double").cast("long"))
      .withColumn("gameDateTimeEst", F.to_date(try_cast("gameDateTimeEst", "timestamp"))))

# numMinutes: either a number ("34.5") or "mm:ss" ("34:30")
txt = F.col("numMinutes")
mmss_pattern = r"^(\d+):(\d{1,2})$"
mmss_value = (F.regexp_extract(txt, mmss_pattern, 1).cast("int")
              + F.regexp_extract(txt, mmss_pattern, 2).cast("int") / 60.0)
ps = ps.withColumn(
    "numMinutes",
    F.coalesce(try_cast("numMinutes", "double"),
               F.when(txt.rlike(mmss_pattern), mmss_value)),
)

# COMMAND ----------
# ---------- step 2: row filters ----------
def is_true(cond):
    """pandas treats NaN as False in boolean masks; Spark gives NULL, so coalesce to False"""
    return F.coalesce(cond, F.lit(False))

no_minutes = F.col("numMinutes").isNull() | (F.col("numMinutes") == 0)
no_activity = reduce(lambda a, b: a & b,
                     [F.coalesce(F.col(c), F.lit(0.0)) == 0 for c in ACTIVITY_COLUMNS])
dnp_comment = is_true(F.col("comment").rlike(r"^(?:DNP|DND|NWT)"))
did_not_play = no_minutes & (no_activity | dnp_comment)

ps = (ps
      .filter(~is_true(F.col("playerteamCity").isin(EXCLUDED_CITIES)))
      .filter(~is_true(F.col("gameType").contains("All-Star Game")))
      .filter(~did_not_play)
      .dropna(subset=["playerteamName", "points", "gameType", "win", "home"]))

# COMMAND ----------
# ---------- step 3: normalize values ----------
ps = (ps
      .replace(GAME_TYPE_MAP, subset=["gameType"])
      .replace(CITY_NAME_MAP, subset=["playerteamCity", "opponentteamCity"])
      .withColumn("numMinutes", F.when(F.col("numMinutes") == 0, F.lit(None)).otherwise(F.col("numMinutes"))))

# gameLabel normalisation (port of norm_label)
lbl = F.regexp_replace(F.col("gameLabel"), r"\s+", " ")
lbl = F.trim(lbl)
lbl = F.regexp_replace(lbl, r"^(East|West)\s*-\s*", "$1 ")
lbl = F.regexp_replace(lbl, r"Conf\.", "Conference")
lbl = F.regexp_replace(lbl, r"^[ -]+|[ -]+$", "")
lbl = F.when(lbl == "", F.lit(None)).otherwise(lbl)
ps = ps.withColumn("gameLabel", lbl)

# seriesGameNumber: keep the first run of digits, 0 -> NULL
digits = F.regexp_extract(F.col("seriesGameNumber").cast("string"), r"(\d+)", 1)
num = F.when(digits != "", digits.cast("int"))
ps = (ps
      .withColumn("seriesGameNumber", F.when(num == 0, F.lit(None)).otherwise(num))
      .withColumn("win", F.col("win").cast("int"))
      .withColumn("home", F.col("home").cast("int")))

# COMMAND ----------
# ---------- step 4: rename columns ----------
for old, new in COLUMN_RENAME_MAP.items():
    ps = ps.withColumnRenamed(old, new)

# ---------- step 5: fix player names from the cleaned players table ----------
players = (spark.table(tbl("silver_players"))
           .select(F.col("player_id").cast("long").alias("player_id"),
                   F.col("player_name").alias("_clean_name"))
           .dropDuplicates(["player_id"]))

raw_name = F.when(F.col("firstName").isNotNull() & F.col("lastName").isNotNull(),
                  F.concat_ws(" ", F.col("firstName"), F.col("lastName")))
ps = (ps.join(players, "player_id", "left")
        .withColumn("player_name", F.coalesce(F.col("_clean_name"), raw_name))
        .drop("_clean_name", "firstName", "lastName", "gameDate", "comment")
        .dropna(subset=["player_name"]))

# COMMAND ----------
# ---------- step 6: team ids + season from the games table ----------
games = (spark.table(tbl("silver_games"))
         .select(F.col("game_id").cast("long").alias("game_id"),
                 F.col("home_team_id").cast("long").alias("home_team_id"),
                 F.col("away_team_id").cast("long").alias("away_team_id"))
         .dropDuplicates(["game_id"]))

ps = ps.join(F.broadcast(games), "game_id", "inner")      # inner = same as isin() + left merge
is_home = F.col("home") == 1
ps = (ps
      .withColumn("player_team_id",   F.when(is_home, F.col("home_team_id")).otherwise(F.col("away_team_id")))
      .withColumn("opponent_team_id", F.when(is_home, F.col("away_team_id")).otherwise(F.col("home_team_id")))
      .drop("home_team_id", "away_team_id"))

# season is encoded in the game id: 0022400001 -> "22400001" -> yy = 24 -> 2024
ids = F.lpad(F.col("game_id").cast("string"), 8, "0")
yy = F.substring(ids, 2, 2).cast("int")
ps = ps.withColumn("season", F.when(yy >= 46, 1900 + yy).otherwise(2000 + yy))

# COMMAND ----------
# ---------- step 7: data-quality flags (kept in a column, rows are not dropped) ----------
c = F.col
calc_points = 2 * c("field_goals_made") + F.coalesce(c("three_points_made"), F.lit(0.0)) + c("free_throws_made")
pct_gt_1 = ((c("field_goals_percentage") > 1) |
            (c("three_points_percentage") > 1) |
            (c("free_throws_percentage") > 1))

flag_list = [
    F.when(c("played_minutes") > MAX_PLAUSIBLE_MINUTES, F.lit("minutes_gt_70")),
    F.when(c("personal_fouls") > 6, F.lit("fouls_gt_6")),
    F.when(c("points") > 100, F.lit("points_gt_100")),
    F.when(pct_gt_1, F.lit("percentage_gt_1")),
    F.when(calc_points.isNotNull() & (calc_points != c("points")), F.lit("points_mismatch")),
]
flags = F.concat_ws(";", *flag_list)            # concat_ws skips NULLs
ps = ps.withColumn("dq_flag", F.when(flags == "", F.lit(None)).otherwise(flags))

# ---------- step 8: stats that were not tracked in early seasons -> NULL ----------
for col, first_season in STAT_TRACKED_FROM.items():
    ps = ps.withColumn(col, F.when(c("season") < first_season, F.lit(None)).otherwise(c(col)))

for made, att, pct in [("field_goals_made", "field_goals_attempted", "field_goals_percentage"),
                       ("three_points_made", "three_points_attempted", "three_points_percentage"),
                       ("free_throws_made", "free_throws_attempted", "free_throws_percentage")]:
    bad = c(made) > c(att)
    ps = (ps.withColumn(pct, F.when(bad, F.lit(None)).otherwise(c(pct)))   # pct first (uses original att)
            .withColumn(att, F.when(bad, F.lit(None)).otherwise(c(att))))

ps = ps.withColumn(
    "is_starter",
    F.when(c("season") >= STARTERS_TRACKED_FROM, c("starting_position").isNotNull()))

# ---------- final select + types ----------
# dq_flag is kept as an audit column (the pandas script computed it but dropped it)
ps = ps.select(*FINAL_COLUMNS, "dq_flag")
for col in INT_COLUMNS:
    ps = ps.withColumn(col, c(col).cast("int"))

save(ps, "silver_player_statistics")     # Delta tables are unordered: use ORDER BY when querying