import os
import re
import pandas as pd
import numpy as np 

RAW_DATA_DIR = os.environ.get(
    "NBA_RAW_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\row_data\\"
)
PROCESSED_DATA_DIR = os.environ.get(
    "NBA_PROCESSED_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\proccessed\\"
)

CITY_MAP ={
    'LA': 'Los Angeles',
    'Ft. Wayne Zollner':'Fort Wayne',
    }

FILL_ARENA_NAME_BY_TEAM = True

ARRENA_TEAMS_NAME = {
    "Spurs": "Frost Bank Center",
    "Knicks": "Madison Square Garden",
    "Thunder": "Paycom Center",
    "Cavaliers": "Rocket Mortgage FieldHouse",
    "Pistons": "Little Caesars Arena",
    "Timberwolves": "Target Center",
    "Lakers": "Crypto.com Arena",
    "76ers": "Wells Fargo Center",
    "Celtics": "TD Garden",
    "Rockets": "Toyota Center",
    "Raptors": "Scotiabank Arena",
    "Magic": "Kia Center",
    "Hawks": "State Farm Arena",
    "Nuggets": "Ball Arena",
    "Suns": "Footprint Center",
    "Trail Blazers": "Moda Center",
    "Clippers": "Intuit Dome",
    "Hornets": "Spectrum Center",
    "Mavericks": "American Airlines Center",
    "Pacers": "Gainbridge Fieldhouse",
    "Heat": "Kaseya Center",
    "Kings": "Golden 1 Center",
    "Jazz": "Delta Center",
    "Bulls": "United Center",
    "Bucks": "Fiserv Forum",
    "Wizards": "Capital One Arena",
    "Warriors": "Chase Center",
    "Nets": "Barclays Center",
    "Pelicans": "Smoothie King Center",
    "Grizzlies": "FedExForum",
    "Bobcats": "Spectrum Center",  
    "SuperSonics": "KeyArena",
    "Bullets": "Capital Centre",
    "Braves": "Buffalo Memorial Auditorium",
    "Royals": "Cincinnati Gardens",
    "Nationals": "Onondaga War Memorial",
    "Zephyrs": "Chicago Coliseum",
    "Packers": "Chicago Amphitheater",
    "Blackhawks": "Wharton Field House",
    "Stripes": "Exhibition Team",
    "Stars": "Exhibition Team",
    "Team Melo": "All-Star Exhibition",
    "Team T-Mac": "All-Star Exhibition"
}
CITY_STATE_MAP = {
    "San Antonio": "TX",
    "New York": "NY",
    "Oklahoma City": "OK",
    "Cleveland": "OH",
    "Detroit": "MI",
    "Minneapolis": "MN",
    "Los Angeles": "CA",
    "Philadelphia": "PA",
    "Boston": "MA",
    "Houston": "TX",
    "Toronto": "ON", 
    "Orlando": "FL",
    "Atlanta": "GA",
    "Denver": "CO",
    "Phoenix": "AZ",
    "Portland": "OR",
    "Charlotte": "NC",
    "Dallas": "TX",
    "Indianapolis": "IN",
    "Miami": "FL",
    "Sacramento": "CA",
    "Salt Lake City": "UT",
    "Chicago": "IL",
    "Milwaukee": "WI",
    "Washington": "DC",
    "San Francisco": "CA",
    "Brooklyn": "NY",
    "New Orleans": "LA",
    "Memphis": "TN",
    "Seattle": "WA",
    "Vancouver": "BC",  
    "Buffalo": "NY",
    "Cincinnati": "OH",
    "Baltimore": "MD",
    "St. Louis": "MO",
    "Syracuse": "NY",
    "Rochester": "NY",
    "Fort Wayne": "IN",
    "Moline": "IL",
    "Golden State": "CA",
    "Indiana": "IN",
    "Utah": "UT",
    "Minnesota": "MN",
    "New Jersey": "NJ",
    "Kansas City": "MO",
    "Kansas City-Omaha": "MO",
    "San Diego": "CA",
    "Capital": "MD",
    "Tri-Cities": "IL",
}

COLUMNS_NAME_MAP = {
    'gameId':'game_id',
    'gameDateTimeEst':'game_date',
    'hometeamCity':'home_team_city',
    'hometeamName':'home_team_name',
    'hometeamId':'home_team_id',
    'awayteamCity':'away_team_city',
    'awayteamName':'away_team_name',
    'awayteamId':'away_team_id',
    'homeScore':'home_team_score',
    'awayScore':'away_team_score',
    'winner':'winner_team_id',
    'gameType':'game_type',
    'arenaName':'arena_name',
    'arenaCity':'arena_city',
    'arenaState':'arena_state',
    'winnerTeam':'winner_team_name',
    'gameLabel':'game_label',                    
    'seriesGameNumber':'series_game_number',     
}

FINAL_COLUMNS = [ 'game_id',             
    'game_date',
    'home_team_id',
    'home_team_name',
    'home_team_name_at_time',    
    'home_team_city',
    'away_team_id',
    'away_team_name',
    'away_team_name_at_time',    
    'away_team_city',
    'home_team_score',
    'away_team_score',
    'winner_team_id',
    'winner_team_name',
    'game_type',
    'game_label',                
    'series_game_number',        
    'attendance',
    'arena_name',
    'arena_city',
    'arena_state',
    ]

CUP_LABELS = {'NBA Emirates Cup': 'NBA Cup', 'Emirates NBA Cup': 'NBA Cup'}
ATTENDANCE_CHECK_ABOVE = 30000     

def add_flag(flags: pd.Series, mask, text):
    """append `text` to the dq_flag of the rows where mask is True"""
    flags[mask] = np.where(flags[mask] == "", text, flags[mask] + ";" + text)


def norm_label(s):
    if pd.isna(s):
        return pd.NA
    s = re.sub(r"\s+", " ", str(s)).strip()
    s = re.sub(r"^(East|West)\s*-\s*", r"\1 ", s)
    s = s.replace("Conf.", "Conference").strip(" -")
    return s or pd.NA


def load_team_reference():
    th = pd.read_csv(RAW_DATA_DIR + "TeamHistories.csv")
    for c in ["teamCity", "teamName", "league"]:
        th[c] = th[c].str.strip()
    th = th[th["league"].str.contains('NBA') & ~th["teamCity"].isin(["All-Star", "East", "West"])].copy()
    th["teamCity"] = th["teamCity"].replace(CITY_MAP)
    th["full"] = (th["teamCity"] + " " + th["teamName"]).str.strip()
    current = th.sort_values("seasonFounded").groupby("teamId")["full"].last()
    return set(th["teamId"]), current.to_dict()


def filter_non_nba_games(Games: pd.DataFrame, valid_ids) -> pd.DataFrame:
    bad = ~(Games["hometeamId"].isin(valid_ids) & Games["awayteamId"].isin(valid_ids))
    return Games[~bad].copy()


def fill_arena(Games: pd.DataFrame) -> pd.DataFrame:
    before = Games[['arenaName', 'arenaCity', 'arenaState']].isna()
    Games['arenaCity'] = Games['arenaCity'].fillna(Games['hometeamCity'])
    if FILL_ARENA_NAME_BY_TEAM:
        Games['arenaName'] = Games['arenaName'].fillna(Games['_home_nick'].map(ARRENA_TEAMS_NAME))
    Games['arenaState'] = Games['arenaState'].fillna(Games['hometeamCity'].map(CITY_STATE_MAP))
    after = Games[['arenaName', 'arenaCity', 'arenaState']].notna()
    Games['arena_imputed'] = (before & after).any(axis=1)
    return Games


def add_season(Games: pd.DataFrame) -> pd.DataFrame:
    ids = Games["gameId"].astype(str).str.zfill(8)
    yy = ids.str[1:3].astype(int)
    Games["season"] = np.where(yy >= 46, 1900 + yy, 2000 + yy)
    Games["season_label"] = Games["season"].astype(str) + "-" + ((Games["season"] + 1) % 100).astype(str).str.zfill(2)
    return Games


def fix_scores(Games: pd.DataFrame) -> pd.DataFrame:
    flags = pd.Series("", index=Games.index)
    zero = (Games["homeScore"] == 0) & (Games["awayScore"] == 0)
    tie = (Games["homeScore"] == Games["awayScore"]) & ~zero
    add_flag(flags, zero, "score_missing_0_0")
    add_flag(flags, tie, "tied_score_with_winner")
    Games["homeScore"] = Games["homeScore"].astype("Int64").mask(zero | tie)
    Games["awayScore"] = Games["awayScore"].astype("Int64").mask(zero | tie)

    add_flag(flags, Games["attendance"] > ATTENDANCE_CHECK_ABOVE, "attendance_gt_30000")

    Games["dq_flag"] = flags.replace("", pd.NA)
    return Games

def drop_columns_and_fix_dtypes(Games:pd.DataFrame)->pd.DataFrame:
    Games = Games.drop(columns=['gameSubtype','gameSubLabel','arenaId','officials','gameDate'])
    Games['gameDateTimeEst'] = pd.to_datetime(Games['gameDateTimeEst'])
    Games = Games[Games["gameDateTimeEst"] >= "1949-07-01"]
    Games = Games.copy()                                                             
    Games['gameDateTimeEst'] = pd.to_datetime(Games['gameDateTimeEst']).dt.date

    Games['attendance'] = pd.to_numeric(Games['attendance'], errors='coerce')
    Games['attendance'] = Games['attendance'].mask(Games['attendance'] == 0).round().astype('Int64')

    Games['hometeamCity'] = Games['hometeamCity'].str.strip()
    Games['awayteamCity'] = Games['awayteamCity'].str.strip()

    Games['gameType'] = Games['gameType'].str.strip()
    Games['gameType'] = Games['gameType'].replace(CUP_LABELS)

    Games['gameLabel'] = Games['gameLabel'].map(norm_label).astype("string")
    num = Games['seriesGameNumber'].astype(str).str.extract(r"(\d+)")[0]
    num = pd.to_numeric(num).astype("Int64")
    Games['seriesGameNumber'] = num.mask(num == 0)

    
    for c in ['arenaName', 'arenaCity', 'arenaState']:                               
        Games[c] = Games[c].astype("string").str.strip().replace("", pd.NA)
    return Games


def  normalize_values(Games:pd.DataFrame, current_name:dict)->pd.DataFrame:
    Games['_home_nick'] = Games['hometeamName'].str.strip()                          
    for side in ['home', 'away']:
        city = Games[f'{side}teamCity'].str.strip().replace(CITY_MAP)
        Games[f'{side}teamCity'] = city
        Games[f'{side}_team_name_at_time'] = (city + " " + Games[f'{side}teamName'].str.strip()).str.strip()
        Games[f'{side}teamName'] = Games[f'{side}teamId'].map(current_name)
    Games["winnerTeam"] = Games["winner"].map(current_name)
    return Games

def rename_columns(Games:pd.DataFrame)->pd.DataFrame:
    return Games.rename(columns=COLUMNS_NAME_MAP)

def load_data():
    return pd.read_csv(RAW_DATA_DIR + "Games_filled.csv", low_memory=False)

def clean_games() ->pd.DataFrame:
    Games = load_data()
    valid_ids, current_name = load_team_reference()                                   
    Games = Games.drop_duplicates("gameId")                                           
    Games = normalize_values(Games, current_name)
    Games = drop_columns_and_fix_dtypes(Games)
    Games = filter_non_nba_games(Games, valid_ids)                                   
    Games = fill_arena(Games)                                                       
    Games = fix_scores(Games)                                                         
    Games = rename_columns(Games)
    
    Games = Games[FINAL_COLUMNS]
    Games = Games.sort_values(["game_date", "game_id"]).reset_index(drop=True)         
    
    return Games
    
    
    
if __name__ == "__main__":
    Games = clean_games()
    Games.to_csv(PROCESSED_DATA_DIR + "games_cleaned.csv", index=False)   
