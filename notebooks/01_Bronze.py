# Databricks notebook source

import re
from pyspark.sql import functions as F
from pyspark.sql import DataFrame

CATALOG = "workspace"
SCHEMA  = "nba_statistics"
RAW_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/raw"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw")

def tbl(name: str) -> str:
    return f"{CATALOG}.{SCHEMA}.{name}"

def save(df: DataFrame, name: str) -> None:
    (df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl(name)))


def ingest_bronze(file_name: str, table_name: str, multiline: bool = False) -> None:
    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .option("quote", '"')
        .option("escape", '"')
        .option("multiLine", multiline)     
        .csv(f"{RAW_PATH}/{file_name}")
    )
    # keep the original camelCase names, only strip characters Delta does not allow
    for c in df.columns:
        df = df.withColumnRenamed(c, re.sub(r"[^0-9a-zA-Z_]+", "_", c.strip()))
    df = (df
          .withColumn("_ingested_at", F.current_timestamp())
          .withColumn("_source_file", F.col("_metadata.file_path")))
    save(df, table_name)
    print(f"{table_name}: written")

ingest_bronze("TeamHistories.csv",    "bronze_team_histories")
ingest_bronze("Players.csv",          "bronze_players")
ingest_bronze("Games_filled.csv",     "bronze_games", multiline=True)
ingest_bronze("PlayerStatistics.csv", "bronze_player_statistics")   

# COMMAND ----------
for t in ["bronze_team_histories", "bronze_players", "bronze_games", "bronze_player_statistics"]:
    print(f"{t:30s} {spark.table(tbl(t)).count():>12,} rows")