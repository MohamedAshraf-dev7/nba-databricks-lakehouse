# Databricks notebook source

import re
from functools import reduce
from pyspark.sql import functions as F
from pyspark.sql import DataFrame, Window
from pyspark.sql import Row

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

def to_int(col: str):
    return try_cast(col, "double").cast("int")

def is_true(cond):
    """pandas treats NaN as False in boolean masks; Spark gives NULL -> coalesce to False"""
    return F.coalesce(cond, F.lit(False))

c = F.col


CITY_MAP = {"LA": "Los Angeles", "Ft. Wayne Zollner": "Fort Wayne"}
ACTIVE_SENTINEL = 2100
MISSING_ROWS = [
    dict(teamId=1610612755, teamCity="Syracuse", teamName="Nationals", teamAbbrev="SYR",
         seasonFounded=1949, seasonActiveTill=1962, league="NBA"),
]
COLUMN_NAME_MAP = {
    "teamId": "team_id", "teamCity": "team_city", "teamName": "team_name",
    "teamAbbrev": "team_abbreviation", "seasonFounded": "season_founded",
    "seasonActiveTill": "season_active_till",
}
FINAL_COLUMNS = [
    "team_id", "team_city", "team_name", "team_name_at_time", "team_abbreviation",
    "season_founded", "season_active_till", "is_active",
]

# COMMAND ----------
# ---------- load + types + trim ----------
th = (spark.table(tbl("bronze_team_histories"))
      .select(to_long("teamId").alias("teamId"),
              F.trim(c("teamCity")).alias("teamCity"),
              F.trim(c("teamName")).alias("teamName"),
              F.trim(c("teamAbbrev")).alias("teamAbbrev"),
              to_int("seasonFounded").alias("seasonFounded"),
              to_int("seasonActiveTill").alias("seasonActiveTill"),
              F.trim(c("league")).alias("league")))

# ---------- apply_row_filters: NBA teams only, no All-Star placeholders ----------
th = (th.filter(is_true(c("league").contains("NBA")))
        .filter(~is_true(c("teamCity").isin("All-Star", "East", "West"))))

# ---------- add_missing_rows ----------
for r in MISSING_ROWS:
    exists = (th.filter((c("teamId") == r["teamId"]) & (c("seasonFounded") <= r["seasonActiveTill"]))
                .limit(1).count() > 0)
    if not exists:
        missing = (spark.createDataFrame([Row(**r)])
                   .select(c("teamId").cast("long"), "teamCity", "teamName", "teamAbbrev",
                           c("seasonFounded").cast("int"), c("seasonActiveTill").cast("int"), "league"))
        th = th.unionByName(missing)

# COMMAND ----------
# ---------- normalize_values ----------
th = th.replace(CITY_MAP, subset=["teamCity"])
th = th.withColumn(
    "team_name_at_time",
    F.when(c("teamCity").isNotNull() & c("teamName").isNotNull(),
           F.trim(F.concat_ws(" ", c("teamCity"), c("teamName")))))

# teamName := latest "city + name" of the franchise (pandas groupby().last() = last non-null)
w = (Window.partitionBy("teamId").orderBy("seasonFounded")
           .rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing))
th = th.withColumn("teamName", F.last("team_name_at_time", ignorenulls=True).over(w))

# ---------- fix_active_seasons ----------
th = th.withColumn(
    "seasonActiveTill",
    F.when(c("seasonActiveTill") == ACTIVE_SENTINEL, F.lit(None)).otherwise(c("seasonActiveTill")))
th = th.withColumn("is_active", c("seasonActiveTill").isNull())

# ---------- rename + finalize ----------
for old, new in COLUMN_NAME_MAP.items():
    th = th.withColumnRenamed(old, new)

th = th.select(*FINAL_COLUMNS)
save(th, "silver_teams_history")

# COMMAND ----------
display(spark.table(tbl("silver_teams_history")).orderBy("team_id", "season_founded"))