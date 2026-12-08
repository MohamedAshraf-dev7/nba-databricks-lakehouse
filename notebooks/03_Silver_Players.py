# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Silver: players
# MAGIC Port of `cleaning_players.py`. Inputs: `bronze_players`, `bronze_player_statistics`. Output: `silver_players`.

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

c = F.col

# Keep the dq_flag audit column in the table (your pandas script computed it, then dropped it).
KEEP_AUDIT_COLUMNS = True

# COMMAND ----------
# ---------- constants (same as the pandas script) ----------
SNAPSHOT_SEASON = 2025
PLACEHOLDER_BIRTHDATES = ["1900-01-01"]

SCHOOL_NAME_MAP = {
    "California State-Fullerton": "Cal State-Fullerton",
    "California State-Los Angeles": "Cal State-LA",
    "California State-Santa Barbara": "Cal State-Santa Barbara",
    "California State-Bakersfield": "Cal State-Bakersfield",
    "California State-Poly Pomona": "Cal Poly-Pomona",
    "Virginia Commonwealth": "VCU",
    "Va Commonwealth": "VCU",
    "Louisiana-Lafayette": "Louisiana-Lafayette",
    "Louisana-Lafayette": "Louisiana-Lafayette",
    "St. John's (NY)": "St. John's",
    "St. John's, N.Y.": "St. John's",
    "St. Mary's (CA)": "St. Mary's",
    "St. Mary's College": "St. Mary's",
    "Detroit": "Detroit Mercy",
    "Texas-Austin": "University of Texas at Austin",
    "Texas": "University of Texas at Austin",
    "Fenerbahce Ulker": "Fenerbahce",
}
COUNTRY_NAME_MAP = {
    "México": "Mexico",
    "Korea": "South Korea",
    "United Kingdom": "England",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "DRC": "Democratic Republic of the Congo",
    "Macedonia": "North Macedonia",
    "St. Vincent & Grenadines": "Saint Vincent and the Grenadines",
}
COLUMNS_RENAME_MAP = {
    "personId": "player_id", "birthDate": "player_birthdate",
    "heightInches": "player_height_cm", "bodyWeightLbs": "player_weight_kg",
    "jersey": "player_jersey", "draftYear": "draft_year", "fromYear": "from_year",
    "toYear": "to_year", "school": "player_school", "country": "player_country",
    "draftRound": "draft_round", "draftNumber": "draft_number",
    "nbaFlag": "is_nba", "dleagueFlag": "is_dleague", "gamesPlayedFlag": "has_played_game",
}
FINAL_COLUMNS = [
    "player_id", "player_name", "player_birthdate", "player_school", "player_country",
    "player_height_cm", "player_weight_kg", "player_jersey", "player_jersey_raw",
    "player_position", "primary_position", "is_undrafted",
    "draft_year", "draft_round", "draft_number", "years_playing",
    "from_year", "to_year", "is_active", "is_nba", "is_dleague", "has_played_game",
]
NUMERIC_COLUMNS = [
    "guard", "forward", "center", "heightInches", "bodyWeightLbs",
    "draftYear", "draftRound", "draftNumber", "fromYear", "toYear",
    "nbaFlag", "dleagueFlag", "gamesPlayedFlag",
]

# COMMAND ----------
# ---------- load, types, placeholders ----------
pl = spark.table(tbl("bronze_players"))
for col in NUMERIC_COLUMNS:
    pl = pl.withColumn(col, try_cast(col, "double"))

pl = (pl
      .withColumn("personId", to_long("personId"))
      .withColumn("birthDate",
                  F.when(c("birthDate").isin(PLACEHOLDER_BIRTHDATES), F.lit(None)).otherwise(c("birthDate")))
      .dropna(subset=["personId", "firstName"]))

# COMMAND ----------
# ---------- add_derived_fields ----------
is_guard, is_forward, is_center = c("guard") == 1, c("forward") == 1, c("center") == 1

pl = pl.withColumn("primary_position",
                   F.when(is_guard, "Guard").when(is_forward, "Forward").when(is_center, "Center"))
position_full = F.concat_ws("-", F.when(is_guard, "Guard"), F.when(is_forward, "Forward"), F.when(is_center, "Center"))
pl = pl.withColumn("player_position", F.when(position_full == "", F.lit(None)).otherwise(position_full))

# is_undrafted: False if any draft field > 0 (wins), True if any == -1, otherwise NULL
drafted   = (c("draftYear") > 0) | (c("draftRound") > 0) | (c("draftNumber") > 0)
undrafted = (c("draftYear") == -1) | (c("draftRound") == -1) | (c("draftNumber") == -1)
pl = pl.withColumn("is_undrafted", F.when(drafted, F.lit(False)).when(undrafted, F.lit(True)))
for col in ["draftYear", "draftRound", "draftNumber"]:
    pl = pl.withColumn(col, F.when(c(col) > 0, c(col)).cast("int"))

active = (c("toYear").isNull() & c("fromYear").isNotNull()
          & is_true(c("nbaFlag") == 1) & is_true(c("gamesPlayedFlag") == 1))
years = F.when(active, SNAPSHOT_SEASON - c("fromYear") + 1).otherwise(c("toYear") - c("fromYear") + 1)
pl = (pl.withColumn("is_active", active)
        .withColumn("years_playing", years.cast("int")))
for col in ["nbaFlag", "dleagueFlag", "gamesPlayedFlag"]:
    pl = pl.withColumn(col, c(col).cast("boolean"))

# COMMAND ----------
# ---------- build_player_name (keep players without birthdate if they actually played) ----------
pl = (pl.withColumn("firstName", F.trim(c("firstName")))
        .withColumn("lastName", F.trim(c("lastName")))
        .withColumn("player_name",
                    F.trim(F.concat(F.coalesce(c("firstName"), F.lit("")), F.lit(" "),
                                    F.coalesce(c("lastName"), F.lit(""))))))

stats = (spark.table(tbl("bronze_player_statistics"))
         .select(to_long("personId").alias("personId"),
                 try_cast("points", "double").alias("_pts"),
                 try_cast("numMinutes", "double").alias("_min")))
played = c("_pts").isNotNull() & ((c("_pts") > 0) | is_true(c("_min") > 0))
keep_ids = (stats.filter(played).select("personId").dropna().distinct()
            .withColumn("_has_stats", F.lit(True)))

pl = (pl.drop("firstName", "lastName")
        .join(keep_ids, "personId", "left")
        .filter(c("birthDate").isNotNull() | is_true(c("_has_stats")))
        .drop("_has_stats"))

# ---------- convert_units_and_dtypes ----------
jersey_raw = F.trim(F.regexp_replace(c("jersey"), r"\s+", " "))
single_number = jersey_raw.rlike(r"^\d{1,2}$")
pl = (pl
      .withColumn("heightInches", F.round(c("heightInches") * 2.54, 1))
      .withColumn("bodyWeightLbs", F.round(c("bodyWeightLbs") * 0.45359237, 1))
      .withColumn("player_jersey_raw", jersey_raw)
      .withColumn("jersey", F.when(single_number, jersey_raw.cast("int")))
      .withColumn("birthDate", F.to_date(try_cast("birthDate", "timestamp"))))

# COMMAND ----------
# ---------- drop_duplicate_people: same name + birthdate -> keep the "richest" row ----------
rich_cols = ["school", "country", "heightInches", "bodyWeightLbs", "jersey", "fromYear", "toYear"]
rich = reduce(lambda a, b: a + b, [F.when(c(x).isNotNull(), 1).otherwise(0) for x in rich_cols])
rich = (rich
        + F.when(F.coalesce(c("guard"), F.lit(0.0)) + F.coalesce(c("forward"), F.lit(0.0))
                 + F.coalesce(c("center"), F.lit(0.0)) > 0, 1).otherwise(0)
        + F.when(c("draftYear").isNotNull(), 1).otherwise(0)
        + F.when(is_true(c("nbaFlag")), 1).otherwise(0))

w = Window.partitionBy("_key").orderBy(c("_rich").desc(), c("personId").asc())
pl = (pl.withColumn("_rich", rich)
        .withColumn("_key", F.concat(F.lower(c("player_name")), F.lit("|"), c("birthDate").cast("string")))
        .withColumn("_rn", F.row_number().over(w))
        .filter(~((c("_rn") > 1) & c("birthDate").isNotNull()))
        .drop("_rich", "_key", "_rn"))

# ---------- normalize_values ----------
pl = (pl.withColumn("school", F.trim(c("school")))
        .replace(SCHOOL_NAME_MAP, subset=["school"])
        .replace(COUNTRY_NAME_MAP, subset=["country"]))

# ---------- add_quality_flags ----------
jan1 = (F.month(c("birthDate")) == 1) & (F.dayofmonth(c("birthDate")) == 1)
late_draft = c("draftYear").isNotNull() & c("fromYear").isNotNull() & (c("draftYear") > c("fromYear"))
flags = F.concat_ws(";",
                    F.when(jan1, F.lit("birthdate_is_jan_1")),
                    F.when(late_draft, F.lit("draft_year_after_from_year")))
pl = pl.withColumn("dq_flag", F.when(flags == "", F.lit(None)).otherwise(flags))

# ---------- drop, rename, finalize ----------
pl = pl.drop("guard", "forward", "center")
for old, new in COLUMNS_RENAME_MAP.items():
    pl = pl.withColumnRenamed(old, new)

cols = FINAL_COLUMNS + (["dq_flag"] if KEEP_AUDIT_COLUMNS else [])
pl = pl.select(*cols)
for col in ["draft_year", "draft_round", "draft_number", "years_playing", "from_year", "to_year", "player_jersey"]:
    pl = pl.withColumn(col, c(col).cast("int"))

save(pl, "silver_players")

# COMMAND ----------
print("silver_players rows:", spark.table(tbl("silver_players")).count())
display(spark.table(tbl("silver_players")).limit(10))