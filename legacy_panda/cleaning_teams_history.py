import pandas as pd 
import numpy as np
from datetime import datetime
import os


RAW_DATA_DIR = os.environ.get(
    "NBA_RAW_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\row_data\\"
)
PROCESSED_DATA_DIR = os.environ.get(
    "NBA_PROCESSED_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\proccessed\\"
)

COLUMN_NAME_MAP = {
    "teamId":"team_id",
    "teamCity":"team_city",
    "teamName":"team_name",
    "teamAbbrev":"team_abbreviation",
    "seasonFounded":"season_founded",
    "seasonActiveTill":"season_active_till",
}

CITY_MAP = {
    "LA": "Los Angeles",
    "Ft. Wayne Zollner": "Fort Wayne",
    }


ACTIVE_SENTINEL = 2100         

MISSING_ROWS = [
    dict(teamId=1610612755, teamCity="Syracuse", teamName="Nationals", teamAbbrev="SYR",
        seasonFounded=1949, seasonActiveTill=1962, league="NBA"),
]

FINAL_COLUMNS = [
    "team_id", "team_city", "team_name", "team_name_at_time", "team_abbreviation",
    "season_founded", "season_active_till", "is_active",
]


def load_data():
    th = pd.read_csv(RAW_DATA_DIR +'TeamHistories.csv')
    return th


def rename_columns(th:pd.DataFrame)->pd.DataFrame:
    return th.rename(columns=COLUMN_NAME_MAP)

    
def normalize_values(th:pd.DataFrame)->pd.DataFrame:
    th["teamCity"] = th["teamCity"].replace(CITY_MAP)
    th["team_name_at_time"] = (th["teamCity"] + " " + th["teamName"]).str.strip()
    latest = th.sort_values("seasonFounded").groupby("teamId")["team_name_at_time"].last()
    th["teamName"] = th["teamId"].map(latest)
    return th
    
    
def apply_row_filters(th: pd.DataFrame) -> pd.DataFrame:
    th["teamAbbrev"]=th["teamAbbrev"].str.strip()
    th["teamCity"]=th["teamCity"].str.strip()
    th["teamName"]=th["teamName"].str.strip()
    th["league"]=th["league"].str.strip()                             
    th = th[th["league"].str.contains('NBA')]
    th = th[~th['teamCity'].isin(["All-Star","East","West"])]
    
    return th.copy()                                                   


def add_missing_rows(th: pd.DataFrame) -> pd.DataFrame:
    for r in MISSING_ROWS:
        exists = ((th["teamId"] == r["teamId"]) & (th["seasonFounded"] <= r["seasonActiveTill"])).any()
        if not exists:
            th = pd.concat([th, pd.DataFrame([r])], ignore_index=True)
    return th


def fix_active_seasons(th: pd.DataFrame) -> pd.DataFrame:
    sentinel = th["seasonActiveTill"] == ACTIVE_SENTINEL
    th["seasonActiveTill"] = th["seasonActiveTill"].astype("Int64").mask(sentinel)
    th["is_active"] = th["seasonActiveTill"].isna()
    return th


def finalize(th: pd.DataFrame) -> pd.DataFrame:
    th = th.sort_values(["team_id", "season_founded"]).reset_index(drop=True)
    return th[FINAL_COLUMNS]



def clean_team_history() -> pd.DataFrame:
    th = load_data()
    
    th = apply_row_filters(th)      
    th = add_missing_rows(th)       
    th = normalize_values(th)
    th = fix_active_seasons(th)     
    th = rename_columns(th)
    th = finalize(th)               
    return th



if __name__ == "__main__":
    th = clean_team_history()
    th.to_csv(PROCESSED_DATA_DIR + "teams_history_cleaned.csv", index=False)

    








