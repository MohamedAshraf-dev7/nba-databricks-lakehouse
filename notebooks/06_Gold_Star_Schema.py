# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Gold: star schema + validation
# MAGIC Port of `build_star_schema.py`.
# MAGIC Inputs: `silver_players`, `silver_games`, `silver_teams_history`, `silver_player_statistics`.
# MAGIC Outputs: `dim_player`, `dim_team`, `dim_game`, `fact_player_box_score`.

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
silver_players = spark.table(tbl("silver_players"))
silver_games   = spark.table(tbl("silver_games"))
team_history   = spark.table(tbl("silver_teams_history"))
player_stats   = spark.table(tbl("silver_player_statistics"))

# dim_player
dim_player = silver_players.withColumnRenamed("player_id", "player_key")

# dim_team: one row per team_id. pandas groupby().last() takes the last NON-NULL value
# of each column ordered by season_founded - this reproduces that.
w = (Window.partitionBy("team_id").orderBy("season_founded")
           .rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing))
other_cols = [col for col in team_history.columns if col != "team_id"]
dim_team = (team_history
            .select("team_id", *[F.last(col, ignorenulls=True).over(w).alias(col) for col in other_cols])
            .dropDuplicates(["team_id"])
            .withColumnRenamed("team_id", "team_key"))

# dim_game
dim_game = silver_games.withColumnRenamed("game_id", "game_key")

# fact_player_box_score
fact = (player_stats
        .withColumnRenamed("player_id", "player_key")
        .withColumnRenamed("game_id", "game_key")
        .withColumnRenamed("player_team_id", "team_key")
        .withColumnRenamed("opponent_team_id", "opponent_team_key"))

save(dim_player, "dim_player")
save(dim_team,   "dim_team")
save(dim_game,   "dim_game")
save(fact,       "fact_player_box_score")

bounds = spark.table(tbl("dim_game")).agg(F.min("game_date").alias("lo"), F.max("game_date").alias("hi")).first()

dim_date = (
    spark.sql(f"SELECT explode(sequence(to_date('{bounds.lo}'), to_date('{bounds.hi}'), interval 1 day)) AS date")
    .withColumn("date_key", F.date_format("date", "yyyyMMdd").cast("int"))
    .withColumn("year", F.year("date"))
    .withColumn("quarter", F.quarter("date"))
    .withColumn("month", F.month("date"))
    .withColumn("month_name", F.date_format("date", "MMMM"))
    .withColumn("day_of_week", F.date_format("date", "EEEE"))
    .withColumn("is_weekend", F.dayofweek("date").isin(1, 7))
    # NBA season starts in October: Oct 2024 - Jun 2025 -> "2024-25"
    .withColumn("season_start", F.when(F.month("date") >= 10, F.year("date")).otherwise(F.year("date") - 1))
    .withColumn("nba_season", F.concat(F.col("season_start").cast("string"), F.lit("-"),
                                       F.lpad(((F.col("season_start") + 1) % 100).cast("string"), 2, "0")))
)
save(dim_date, "dim_date")

# link the fact table to it
fact = spark.table(tbl("fact_player_box_score")).withColumn("game_date_key", F.date_format("game_date", "yyyyMMdd").cast("int"))
save(fact, "fact_player_box_score")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. Validation (referential integrity + grain) - fails the job on problems

# COMMAND ----------
fact       = spark.table(tbl("fact_player_box_score"))
dim_player = spark.table(tbl("dim_player"))
dim_team   = spark.table(tbl("dim_team"))
dim_game   = spark.table(tbl("dim_game"))

def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok

missing_players = fact.join(dim_player.select("player_key"), "player_key", "left_anti").count()
missing_teams   = fact.join(dim_team.select("team_key"),     "team_key",   "left_anti").count()
missing_opp     = (fact.join(dim_team.select(F.col("team_key").alias("opponent_team_key")),
                             "opponent_team_key", "left_anti").count())
missing_games   = fact.join(dim_game.select("game_key"),     "game_key",   "left_anti").count()
dup_grain       = fact.groupBy("player_key", "game_key").count().filter("count > 1").count()
dup_players     = dim_player.groupBy("player_key").count().filter("count > 1").count()

results = [
    check("no missing player keys",   missing_players == 0, f"({missing_players})"),
    check("no missing team keys",     missing_teams == 0,   f"({missing_teams})"),
    check("no missing opponent keys", missing_opp == 0,     f"({missing_opp})"),
    check("no missing game keys",     missing_games == 0,   f"({missing_games})"),
    check("fact grain unique (player, game)", dup_grain == 0, f"({dup_grain})"),
    check("dim_player key unique",    dup_players == 0,     f"({dup_players})"),
]
if not all(results):
    raise Exception("Validation failed - see output above")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 6. Sanity checks (same as your script's prints)

# COMMAND ----------
print("fact rows:", fact.count())
print("unique games in fact:", fact.select("game_key").distinct().count())
print("rows in dim_game:", dim_game.count())
display(fact.select("points").summary())
display(fact.orderBy("game_date", "game_key", "player_key").limit(10))