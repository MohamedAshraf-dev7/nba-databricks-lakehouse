import os
import re                          
import numpy as np
import pandas as pd


RAW_DATA_DIR = os.environ.get(
    "NBA_RAW_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\row_data\\"
)
PROCESSED_DATA_DIR = os.environ.get(
    "NBA_PROCESSED_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\proccessed\\"
)


EXCLUDED_CITIES = [
    "East NBA All Stars", "Panathinaikos", "Moscow", "Zalgiris Kaunas", "China", "Tel Aviv",
    "Barcelona", "Athens", "Milano", "Vitoria", "Istanbul", "West NBA All Stars",
    "Madrid", "Bilbao", "Haifa", "South East Melbourne", "Adelaide",
    "Buenos Aires", "Sydney", "Brisbane", "Guangzhou", "Melbourne",
    "Beijing", "Perth", "New Zealand", "Team", "Hapoel",
    "SESI/Franca", "Ra'anana", "All-Star",
    "Cairns", "Ratiopharm", "Flamengo", "Berlin", "Shanghai",
]

CITY_NAME_MAP = {
    "LA": "Los Angeles",
    "Ft. Wayne Zollner": "Fort Wayne",
}

GAME_TYPE_MAP = {
    "Pre Season": "Preseason",
    "Emirates NBA Cup": "NBA Cup",
    "NBA Emirates Cup": "NBA Cup",
    "in-season-knockout": "NBA Cup",
}

COLUMN_RENAME_MAP = {
    "personId": "player_id",
    "gameId": "game_id",
    "gameDateTimeEst": "game_date",
    "playerteamCity": "player_team_city",
    "playerteamName": "player_team_name",
    "opponentteamCity": "opponent_team_city",
    "opponentteamName": "opponent_team_name",
    "gameType": "game_type",
    "gameLabel": "game_label",                                
    "gameSubLabel": "game_sub_label",
    "seriesGameNumber": "series_game_number",                
    "startingPosition": "starting_position",                 
    "numMinutes": "played_minutes",
    "fieldGoalsAttempted": "field_goals_attempted",           
    "fieldGoalsMade": "field_goals_made",
    "fieldGoalsPercentage": "field_goals_percentage",
    "threePointersAttempted": "three_points_attempted",      
    "threePointersMade": "three_points_made",                 
    "threePointersPercentage": "three_points_percentage",    
    "freeThrowsAttempted": "free_throws_attempted",
    "freeThrowsMade": "free_throws_made",
    "freeThrowsPercentage": "free_throws_percentage",        
    "reboundsDefensive": "rebounds_defensive",
    "reboundsOffensive": "rebounds_offensive",
    "reboundsTotal": "total_rebounds",
    "foulsPersonal": "personal_fouls",
    "plusMinusPoints": "plus_minus_points",
}

FINAL_COLUMNS = [
    "player_id", "game_id", "season", "game_date", "player_name",
    "player_team_id", "player_team_name", "player_team_city",
    "opponent_team_id", "opponent_team_name", "opponent_team_city",
    "game_type", "game_label",
    "game_sub_label", "series_game_number", "win", "home",
    "starting_position", "is_starter",
    "played_minutes", "points", "assists",
    "blocks", "steals", "turnovers", "plus_minus_points",
    "field_goals_attempted", "field_goals_made",
    "field_goals_percentage", "three_points_attempted", "three_points_made",
    "three_points_percentage", "free_throws_attempted", "free_throws_made",
    "free_throws_percentage",
    "rebounds_defensive", "rebounds_offensive", "total_rebounds",
    "personal_fouls",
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


def add_flag(flags: pd.Series, mask, text):
    flags[mask] = np.where(flags[mask] == "", text, flags[mask] + ";" + text)


def norm_label(s):
    if pd.isna(s):
        return pd.NA
    s = re.sub(r"\s+", " ", str(s)).strip()
    s = re.sub(r"^(East|West)\s*-\s*", r"\1 ", s)
    s = s.replace("Conf.", "Conference").strip(" -")
    return s or pd.NA


def did_not_play(ps: pd.DataFrame) -> pd.Series:
    no_minutes = ps["numMinutes"].isna() | (ps["numMinutes"] == 0)
    no_activity = (ps[ACTIVITY_COLUMNS].fillna(0) == 0).all(axis=1)
    dnp_comment = ps["comment"].str.contains(r"^(?:DNP|DND|NWT)", na=False)
    return no_minutes & (no_activity | dnp_comment)



def load_data():
    pl = pd.read_csv(PROCESSED_DATA_DIR + "players_cleaned.csv")
    games = pd.read_csv(PROCESSED_DATA_DIR + "games_cleaned.csv", low_memory=False)
    ps = pd.read_csv(
    RAW_DATA_DIR + "PlayerStatistics.csv",
    dtype={"gameLabel": "string", "gameSubLabel": "string", "comment": "string"},
    low_memory=False,
)
    return pl, games, ps


def drop_columns_and_fix_dtypes(ps: pd.DataFrame) -> pd.DataFrame:
    ps = ps.drop(
        columns=[
            "opponentteamId", "playerteamId",
        ]
    )
    ps = ps.dropna(subset=["personId"])
    ps["personId"] = ps["personId"].astype(int)
    ps["personId"] = ps["personId"].replace(PLAYER_ID_FIXES)                
    ps["gameDateTimeEst"] = pd.to_datetime(ps["gameDateTimeEst"]).dt.date
    txt = ps["numMinutes"].astype("string")
    mmss = txt.str.extract(r"^(\d+):(\d{1,2})$")
    ps["numMinutes"] = pd.to_numeric(txt, errors="coerce").fillna(
        pd.to_numeric(mmss[0], errors="coerce") + pd.to_numeric(mmss[1], errors="coerce") / 60
    )
    return ps


def apply_row_filters(ps: pd.DataFrame) -> pd.DataFrame:
    ps = ps[~ps["playerteamCity"].isin(EXCLUDED_CITIES)]
    ps = ps[~ps["gameType"].str.contains("All-Star Game", na=False)]
    ps = ps[~did_not_play(ps)]
    ps = ps.dropna(subset=["playerteamName", "points", "gameType", "win", "home"])
    return ps.copy()


def normalize_values(ps: pd.DataFrame) -> pd.DataFrame:
    ps["gameType"] = ps["gameType"].replace(GAME_TYPE_MAP)
    ps["playerteamCity"] = ps["playerteamCity"].replace(CITY_NAME_MAP)
    ps["opponentteamCity"] = ps["opponentteamCity"].replace(CITY_NAME_MAP)
    ps["numMinutes"] = ps["numMinutes"].mask(ps["numMinutes"] == 0)
    ps["gameLabel"] = ps["gameLabel"].map(norm_label).astype("string")
    num = ps["seriesGameNumber"].astype(str).str.extract(r"(\d+)")[0]
    num = pd.to_numeric(num).astype("Int64")
    ps["seriesGameNumber"] = num.mask(num == 0)
    ps["win"] = ps["win"].astype("Int64")                                    
    ps["home"] = ps["home"].astype("Int64")
    return ps


def rename_columns(ps: pd.DataFrame) -> pd.DataFrame:
    return ps.rename(columns=COLUMN_RENAME_MAP)


def fix_player_names(ps: pd.DataFrame, pl: pd.DataFrame) -> pd.DataFrame:
    raw_name = ps["firstName"] + " " + ps["lastName"]                        
    names = pl.drop_duplicates("player_id").set_index("player_id")["player_name"]
    ps["player_name"] = ps["player_id"].map(names).fillna(raw_name)
    ps = ps.drop(columns=["firstName", "lastName", "gameDate", "comment"], errors="ignore")
    ps = ps.dropna(subset=["player_name"])
    return ps



def add_team_ids_and_season(ps: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    g = games[["game_id", "home_team_id", "away_team_id"]]
    ps = ps[ps["game_id"].isin(g["game_id"])].merge(g, on="game_id", how="left")
    is_home = ps["home"] == 1
    ps["player_team_id"] = np.where(is_home, ps["home_team_id"], ps["away_team_id"])
    ps["opponent_team_id"] = np.where(is_home, ps["away_team_id"], ps["home_team_id"])
    ps = ps.drop(columns=["home_team_id", "away_team_id"])

    ids = ps["game_id"].astype(str).str.zfill(8)
    yy = ids.str[1:3].astype(int)
    ps["season"] = np.where(yy >= 46, 1900 + yy, 2000 + yy)
    return ps


def add_quality_flags(ps: pd.DataFrame) -> pd.DataFrame:
    flags = pd.Series("", index=ps.index)
    add_flag(flags, ps["played_minutes"] > MAX_PLAUSIBLE_MINUTES, "minutes_gt_70")
    add_flag(flags, ps["personal_fouls"] > 6, "fouls_gt_6")
    add_flag(flags, ps["points"] > 100, "points_gt_100")
    pct = ["field_goals_percentage", "three_points_percentage", "free_throws_percentage"]
    add_flag(flags, (ps[pct] > 1).any(axis=1), "percentage_gt_1")
    calc = 2 * ps["field_goals_made"] + ps["three_points_made"].fillna(0) + ps["free_throws_made"]
    add_flag(flags, calc.notna() & (calc != ps["points"]), "points_mismatch")
    ps["dq_flag"] = flags.replace("", pd.NA)
    return ps


def set_untracked_stats_to_null(ps: pd.DataFrame) -> pd.DataFrame:
    for col, first_season in STAT_TRACKED_FROM.items():
        ps[col] = ps[col].mask(ps["season"] < first_season)
    for made, att, pct in [("field_goals_made", "field_goals_attempted", "field_goals_percentage"),
                        ("three_points_made", "three_points_attempted", "three_points_percentage"),
                        ("free_throws_made", "free_throws_attempted", "free_throws_percentage")]:
        bad = ps[made] > ps[att]
        ps.loc[bad, [att, pct]] = np.nan
    ps["is_starter"] = pd.Series(pd.NA, index=ps.index, dtype="boolean")
    tracked = ps["season"] >= STARTERS_TRACKED_FROM
    ps.loc[tracked, "is_starter"] = ps.loc[tracked, "starting_position"].notna()
    return ps


def clean_player_statistics() -> pd.DataFrame:
    pl, games, ps = load_data()        

    ps = drop_columns_and_fix_dtypes(ps)
    ps = apply_row_filters(ps)
    ps = normalize_values(ps)
    ps = rename_columns(ps)
    ps = fix_player_names(ps, pl)
    ps = add_team_ids_and_season(ps, games)     
    ps = add_quality_flags(ps)                  
    ps = set_untracked_stats_to_null(ps)        

    ps = ps[FINAL_COLUMNS]
    ps = ps.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)   
    return ps


if __name__ == "__main__":
    ps = clean_player_statistics()
    ps.to_csv(PROCESSED_DATA_DIR + "players_statistics_cleaned.csv", index=False)
