# NBA Statistics Lakehouse on Databricks

An end-to-end data engineering project that turns raw NBA box-score history into an analytics-ready star schema on **Databricks** (PySpark, Delta Lake, Unity Catalog) and serves it to a **Power BI** dashboard with 40 DAX measures.

The project started as a local pandas pipeline and was migrated to a medallion lakehouse: every cleaning rule was ported to PySpark, validated, and orchestrated as a Databricks Job.

<!-- Replace with a real screenshot: ![Dashboard](docs/images/dashboard_overview.png) -->

---

## Architecture

```mermaid
flowchart LR
    A[Raw CSV files<br/>PlayerStatistics, Players,<br/>Games, TeamHistories] --> B[(Unity Catalog Volume<br/>raw)]
    B --> C[Bronze<br/>raw strings + audit columns]
    C --> D[Silver<br/>typed, cleaned, flagged]
    D --> E[Gold<br/>star schema]
    E --> F[Power BI<br/>semantic model + 40 DAX measures]
```

| Layer | Tables | What happens |
|---|---|---|
| **Bronze** | `bronze_player_statistics`, `bronze_players`, `bronze_games`, `bronze_team_histories` | Raw files stored as strings with `_ingested_at` and `_source_file` audit columns. No type guessing. |
| **Silver** | `silver_teams_history`, `silver_players`, `silver_games`, `silver_player_statistics` | Types, deduplication, name and label normalisation, data-quality flags, era-aware NULLs. |
| **Gold** | `dim_player`, `dim_team`, `dim_game`, `dim_date`, `fact_player_box_score` | Star schema at player-per-game grain, with referential-integrity validation. |

## Data model

```mermaid
erDiagram
    dim_player ||--o{ fact_player_box_score : player_key
    dim_team   ||--o{ fact_player_box_score : team_key
    dim_team   ||--o{ fact_player_box_score : "opponent_team_key (role-playing)"
    dim_game   ||--o{ fact_player_box_score : game_key
    dim_date   ||--o{ fact_player_box_score : game_date_key
```

- **Grain of the fact table:** one row per player per game played (did-not-play rows are removed).
- **`dim_team`** is role-playing: the fact table links to it twice, as the player's team and as the opponent.

## Data quality decisions

Early NBA seasons have gaps, so the pipeline avoids inventing data:

- **Untracked stats become NULL, not 0.** Blocks and steals before 1973, turnovers before 1977, three-point stats before 1979, plus/minus before 1996.
- **Suspect rows are flagged, not dropped.** A `dq_flag` column marks impossible minutes, fouls above 6, points that don't match the shooting line, percentages above 1 and similar issues.
- **Impossible values are nulled.** Made shots greater than attempts, scores of 0-0, and coordinates or dates outside valid ranges.
- **Automated checks** run in the gold notebook (missing player, team, opponent and game keys; duplicate fact grain; duplicate dimension keys) and raise an error if any check fails, so a scheduled run fails visibly.

## Power BI

**Semantic model:** star schema with `fact_player_box_score` at the centre, plus a `_measures` table holding 40 DAX measures deployed with a [TMDL script](powerbi/nba_measures.tmdl).

| Folder | Examples |
|---|---|
| Volume | Total Points, Total Rebounds, Total Assists |
| Per Game | Points per Game, Blocks per Game (counts only seasons where blocks were tracked) |
| Shooting | FG %, 3P %, eFG %, TS %, Free Throw Rate |
| Advanced | Points per 36 Minutes, Efficiency per Game, Double-Doubles, Triple-Doubles |
| Team Results | Wins, Losses, Win %, Home Win %, Away Win % |
| Time Intelligence | Points Prior Season, Points Growth vs Prior Season % |
| Games and League | Avg Attendance, League Home Win % |
| Data Quality | DQ Flagged % |

**Dashboard pages (4):**

1. **League Overview**: league-wide totals and how the game changed over the seasons
2. **Team Performance**: records, home vs away, scoring by team
3. **Player Performance**: leaderboards and a single-player view
4. **Data Quality & Lineage**: flag rates and the pipeline behind the report

<!-- Add screenshots to docs/images and link them here -->

## How to run

1. **Get the data.** Download the NBA CSV files (`PlayerStatistics.csv`, `Players.csv`, `Games_filled.csv`, `TeamHistories.csv`) from [data source link]. They are not stored in this repo (the largest file is about 380 MB).
2. **Create a Databricks workspace.** [Databricks Free Edition](https://www.databricks.com/learn/free-edition) is enough.
3. **Import the notebooks.** Clone this repo into a Databricks Git folder, or import the files in `notebooks/`.
4. **Upload the raw files** to the Volume `/Volumes/workspace/nba/raw/` (created by the first notebook; adjust `CATALOG` and `SCHEMA` at the top of each notebook if you use other names).
5. **Run the notebooks in order**, or create a Job with these dependencies:

   ```
   01_bronze
        └── 02_silver_teams_history
                 ├── 03_silver_players ──┐
                 └── 04_silver_games ────┴── 05_silver_player_statistics
                                                      └── 06_gold_star_schema
   ```
6. **Connect Power BI** to a Databricks SQL warehouse (Get Data > Databricks), import the gold tables, relate the fact table to each dimension on its `_key` column, and mark `dim_date` as the date table.
7. **Add the measures:** open TMDL View in Power BI Desktop, paste `powerbi/nba_measures.tmdl` and click Apply.

## Repository structure

```
nba-databricks-lakehouse/
├── README.md
├── notebooks/                      # Databricks notebooks (source format)
│   ├── 01_bronze.py
│   ├── 02_silver_teams_history.py
│   ├── 03_silver_players.py
│   ├── 04_silver_games.py
│   ├── 05_silver_player_statistics.py
│   └── 06_gold_star_schema.py
├── powerbi/
│   └── nba_measures.tmdl           # 40 DAX measures, TMDL View script
├── legacy_pandas/                  # original local pipeline, kept for reference
│   ├── cleaning_players.py
│   ├── cleaning_games.py
│   ├── cleaning_teams_history.py
│   ├── cleaning_player_statistics.py
│   ├── build_star_schema.py
│   ├── fill_attendance.py
│   └── run_all.py
├── docs/
│   └── images/                     # architecture, dashboard and Job-run screenshots
├── data/
│   └── README.md                   # where to download the raw files (data is git-ignored)
└── .gitignore
```

## Tech stack

Python · PySpark · Delta Lake · Databricks (Unity Catalog, Jobs) · SQL · Power BI · DAX · TMDL

## Design notes and limitations

- **Free Edition constraints:** serverless compute only, limited concurrent tasks and restricted internet access. For that reason the attendance back-fill script (`fill_attendance.py`) stays in the local pipeline, and its output is uploaded as `Games_filled.csv`.
- **Serverless runs with ANSI mode on,** so all type conversions use `try_cast`, which returns NULL for bad text instead of failing the job (the equivalent of `pd.to_numeric(errors="coerce")`).
- **Prior-season measures** need exactly one season selected and ignore other date filters.
- **Not covered yet:** incremental loading (every run overwrites the tables) and CI checks on the notebooks.

## Author

**Mohamed Ashraf**, Data Engineer, Cairo, Egypt
[GitHub](https://github.com/MohamedAshraf-dev7) · [LinkedIn](https://linkedin.com/in/mohamed-ashraf-dev7)
