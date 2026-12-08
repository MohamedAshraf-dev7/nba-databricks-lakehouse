import os
import numpy as np                  
import pandas as pd


RAW_DATA_DIR = os.environ.get(
    "NBA_RAW_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\row_data\\"
)
PROCESSED_DATA_DIR = os.environ.get(
    "NBA_PROCESSED_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\proccessed\\"
)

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
    "personId": "player_id",
    "birthDate": "player_birthdate",
    "heightInches": "player_height_cm",
    "bodyWeightLbs": "player_weight_kg",
    "jersey": "player_jersey",
    "draftYear": "draft_year",
    "fromYear": "from_year",
    "toYear": "to_year",
    "school": "player_school",
    "country": "player_country",
    "draftRound": "draft_round",
    "draftNumber": "draft_number",
    "nbaFlag": "is_nba",
    "dleagueFlag": "is_dleague",
    "gamesPlayedFlag": "has_played_game",
}

FINAL_COLUMNS = [
    "player_id",
    "player_name",
    "player_birthdate",
    "player_school",
    "player_country",
    "player_height_cm",
    "player_weight_kg",
    "player_jersey",
    "player_jersey_raw",     
    "player_position",
    "primary_position",     
    "is_undrafted",          
    "draft_year",
    "draft_round",           
    "draft_number",         
    "years_playing",
    "from_year",
    "to_year",
    "is_active",            
    "is_nba",                
    "is_dleague",           
    "has_played_game",      
]

def add_flag(flags: pd.Series, mask, text):
    """append `text` to the dq_flag of the rows where mask is True"""
    flags[mask] = np.where(flags[mask] == "", text, flags[mask] + ";" + text)

def load_stats_player_ids() -> set:
    st_ = pd.read_csv(RAW_DATA_DIR + "PlayerStatistics.csv", usecols=["personId", "points", "numMinutes"],
                    dtype={"numMinutes": "string"}, low_memory=False)
    minutes = pd.to_numeric(st_["numMinutes"], errors="coerce")
    played = st_["points"].notna() & ((st_["points"] > 0) | (minutes > 0))
    return set(st_.loc[played, "personId"].dropna().astype(int))



def load_data() -> pd.DataFrame:
    return pd.read_csv(RAW_DATA_DIR + "Players.csv", dtype={"jersey": "string"})

def replace_placeholders(pl: pd.DataFrame) -> pd.DataFrame:
    ph = pl["birthDate"].isin(PLACEHOLDER_BIRTHDATES)
    pl["birthDate"] = pl["birthDate"].mask(ph)
    return pl

def add_derived_fields(pl: pd.DataFrame) -> pd.DataFrame:
    """Compute fields that depend on columns which get dropped later
    (guard/forward/center, fromYear/toYear) — must run before those
    columns are removed.
    """

    def get_position(row):
        if row["guard"] == 1:
            return "Guard"
        elif row["forward"] == 1:
            return "Forward"
        elif row["center"] == 1:
            return "Center"
        else:
            return None

    def get_full_position(row):
        parts = [name for name, col in [("Guard", "guard"), ("Forward", "forward"), ("Center", "center")] if row[col] == 1]
        return "-".join(parts) if parts else None

    pl["primary_position"] = pl.apply(get_position, axis=1)              
    pl["player_position"] = pl.apply(get_full_position, axis=1)          
    undrafted = (pl["draftYear"] == -1) | (pl["draftRound"] == -1) | (pl["draftNumber"] == -1)
    pl["is_undrafted"] = pd.Series(pd.NA, index=pl.index, dtype="boolean")
    pl.loc[undrafted, "is_undrafted"] = True
    pl.loc[(pl["draftYear"] > 0) | (pl["draftRound"] > 0) | (pl["draftNumber"] > 0), "is_undrafted"] = False
    for col in ["draftYear", "draftRound", "draftNumber"]:
        pl[col] = pl[col].where(pl[col] > 0).astype("Int64")

    active = pl["toYear"].isna() & pl["fromYear"].notna() & (pl["nbaFlag"] == 1) & (pl["gamesPlayedFlag"] == 1)
    pl["is_active"] = active
    years = pl["toYear"] - pl["fromYear"] + 1
    pl["years_playing"] = years.mask(active, SNAPSHOT_SEASON - pl["fromYear"] + 1).astype("Int64")
    for c in ["nbaFlag", "dleagueFlag", "gamesPlayedFlag"]:             
        pl[c] = pl[c].astype("boolean")
    return pl


def build_player_name(pl: pd.DataFrame, keep_ids=()) -> pd.DataFrame:
    pl["firstName"] = pl["firstName"].str.strip()
    pl["lastName"] = pl["lastName"].str.strip()
    pl["player_name"] = (pl["firstName"].fillna("") + " " + pl["lastName"].fillna("")).str.strip()
    pl = pl.drop(columns=["firstName", "lastName"])
    pl = pl[pl["birthDate"].notna() | pl["personId"].isin(keep_ids)]
    return pl


def convert_units_and_dtypes(pl: pd.DataFrame) -> pd.DataFrame:
    pl["heightInches"] = (pl["heightInches"] * 2.54).round(1)
    pl["bodyWeightLbs"] = (pl["bodyWeightLbs"] * 0.45359237).round(1)
    raw = pl["jersey"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    single = raw.str.fullmatch(r"\d{1,2}").fillna(False)
    pl["player_jersey_raw"] = raw
    pl["jersey"] = pd.to_numeric(raw.where(single), errors="coerce").astype("Int64")
    pl["birthDate"] = pd.to_datetime(pl["birthDate"], errors="coerce").dt.date
    return pl


def drop_duplicate_people(pl: pd.DataFrame) -> pd.DataFrame:
    rich_cols = ["school", "country", "heightInches", "bodyWeightLbs", "jersey", "fromYear", "toYear"]
    rich = pl[rich_cols].notna().sum(axis=1) + (pl[["guard", "forward", "center"]].sum(axis=1) > 0) \
        + (pl["draftYear"].notna()).astype(int) + (pl["nbaFlag"] == 1).fillna(False).astype(int)
    key = pl["player_name"].str.lower() + "|" + pl["birthDate"].astype(str)
    order = pl.assign(_rich=rich, _key=key).sort_values(["_rich", "personId"], ascending=[False, True])
    dups = order[order.duplicated("_key", keep="first") & order["birthDate"].notna()]   
    return pl[~pl.index.isin(dups.index)].copy()


def add_quality_flags(pl: pd.DataFrame) -> pd.DataFrame:
    flags = pd.Series("", index=pl.index)
    bd = pd.to_datetime(pl["birthDate"], errors="coerce")
    jan1 = bd.dt.month.eq(1) & bd.dt.day.eq(1)
    add_flag(flags, jan1, "birthdate_is_jan_1")
    late = pl["draftYear"].notna() & pl["fromYear"].notna() & (pl["draftYear"] > pl["fromYear"])
    add_flag(flags, late, "draft_year_after_from_year")
    pl["dq_flag"] = flags.replace("", pd.NA)
    return pl

def normalize_values(pl: pd.DataFrame) -> pd.DataFrame:
    pl["school"] = pl["school"].str.strip()
    pl["school"] = pl["school"].replace(SCHOOL_NAME_MAP)
    pl["country"] = pl["country"].replace(COUNTRY_NAME_MAP)
    return pl


def drop_unneeded_columns(pl: pd.DataFrame) -> pd.DataFrame:
    return pl.drop(
        columns=[
            "guard", "forward", "center",
        ]
    )

def rename_columns(pl: pd.DataFrame) -> pd.DataFrame:
    return pl.rename(columns=COLUMNS_RENAME_MAP)

def clean_players() -> pd.DataFrame:
    pl = load_data()
    pl = replace_placeholders(pl)                                       
    pl = pl.dropna(subset=["personId", "firstName"])
    pl = add_derived_fields(pl)
    pl = build_player_name(pl, load_stats_player_ids())                  
    pl = convert_units_and_dtypes(pl)
    pl = drop_duplicate_people(pl)                                      
    pl = normalize_values(pl)
    pl = add_quality_flags(pl)                                           
    pl = drop_unneeded_columns(pl)
    pl = rename_columns(pl)
    pl = pl[FINAL_COLUMNS]
    return pl


if __name__ == "__main__":
    pl = clean_players()
    pl.to_csv(PROCESSED_DATA_DIR + "players_cleaned.csv", index=False)
    