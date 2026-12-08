import os
import pandas as pd

PROCESSED_DATA_DIR = os.environ.get(
    "NBA_PROCESSED_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\proccessed\\"
)
GOLD_DATA_DIR = os.environ.get(
    "NBA_GOLD_DATA_DIR", r"C:\Users\user\Downloads\My Projects\nba-statistics\gold\\"
)

def load_cleaned():
    players = pd.read_csv(PROCESSED_DATA_DIR + "players_cleaned.csv")
    games = pd.read_csv(PROCESSED_DATA_DIR + "games_cleaned.csv", low_memory=False)
    team_history = pd.read_csv(PROCESSED_DATA_DIR + "teams_history_cleaned.csv")
    player_stats = pd.read_csv(PROCESSED_DATA_DIR + "players_statistics_cleaned.csv", low_memory=False)
    return players, games, team_history, player_stats


def build_dim_player(players: pd.DataFrame) -> pd.DataFrame:
    dim = players.rename(columns={"player_id": "player_key"})
    return dim


def build_dim_team(team_history: pd.DataFrame) -> pd.DataFrame:
    # Collapse SCD history down to one current row per team_id for the fact join
    current = (
        team_history.sort_values("season_founded")
        .groupby("team_id")
        .last()
        .reset_index()
    )
    dim = current.rename(columns={"team_id": "team_key"})
    return dim


def build_dim_game(games: pd.DataFrame) -> pd.DataFrame:
    dim = games.rename(columns={"game_id": "game_key"})
    return dim


def build_fact_player_box_score(player_stats: pd.DataFrame) -> pd.DataFrame:
    fact = player_stats.rename(columns={
        "player_id": "player_key",
        "game_id": "game_key",
        "player_team_id": "team_key",
        "opponent_team_id": "opponent_team_key",
    })
    return fact


def validate_referential_integrity(fact, dim_player, dim_team, dim_game):
    missing_players = fact[~fact["player_key"].isin(dim_player["player_key"])]
    missing_teams = fact[~fact["team_key"].isin(dim_team["team_key"])]
    missing_games = fact[~fact["game_key"].isin(dim_game["game_key"])]

    print(f"Fact rows: {len(fact)}")
    print(f"Missing player keys: {len(missing_players)}")
    print(f"Missing team keys: {len(missing_teams)}")
    print(f"Missing game keys: {len(missing_games)}")

    return missing_players, missing_teams, missing_games


def build_star_schema():
    players, games, team_history, player_stats = load_cleaned()

    dim_player = build_dim_player(players)
    dim_team = build_dim_team(team_history)
    dim_game = build_dim_game(games)
    fact_player_box_score = build_fact_player_box_score(player_stats)

    validate_referential_integrity(fact_player_box_score, dim_player, dim_team, dim_game)

    return dim_player, dim_team, dim_game, fact_player_box_score


if __name__ == "__main__":
    dim_player, dim_team, dim_game, fact_player_box_score = build_star_schema()

    # os.makedirs(GOLD_DATA_DIR, exist_ok=True)
    # dim_player.to_parquet(GOLD_DATA_DIR + "dim_player.parquet", index=False)
    # dim_team.to_parquet(GOLD_DATA_DIR + "dim_team.parquet", index=False)
    # dim_game.to_parquet(GOLD_DATA_DIR + "dim_game.parquet", index=False)
    # fact_player_box_score.to_parquet(GOLD_DATA_DIR + "fact_player_box_score.parquet", index=False)
    
    
    print(fact_player_box_score.shape)
print(dim_player.shape)
print(dim_team.shape)
print(dim_game.shape)

# Spot check a few rows
print(fact_player_box_score.head())

# Sanity check value ranges
print(fact_player_box_score["points"].describe())
print(fact_player_box_score["game_key"].nunique(),
    "unique games in fact table")
print(dim_game.shape[0], "rows in dim_game")
