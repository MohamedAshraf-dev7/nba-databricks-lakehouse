"""
Fill missing `attendance` values in Games.csv using NBA endpoints.

Run on your own machine (needs internet access to nba.com):

    pip install pandas requests nba_api
    python fill_attendance.py --input Games.csv --output Games_filled.csv

Useful options:
    --since 2010     only try games from 2010 onward (older games often have no
                     attendance recorded, so this saves hours)
    --limit 500      stop after 500 requests (good for a test run)
    --sleep 0.7      seconds to wait between requests (raise it if you get blocked)

How it works:
  1. Finds rows where attendance is null.
  2. For each game, tries the fast CDN box score JSON first, then falls back to
     the stats.nba.com BoxScoreSummaryV2 endpoint.
  3. Saves every result to attendance_cache.csv as it goes, so you can stop with
     Ctrl+C (the output CSV is still written) and re-run later; it resumes where it left off and never re-requests.
  4. Writes the final CSV. Games where the API has no attendance stay null
     (0 or missing values are NOT written, so nothing fake is added).
"""

import argparse
import csv
import os
import time
import warnings

import pandas as pd
import requests

warnings.filterwarnings("ignore", message=".*BoxScoreSummaryV2.*")

CACHE_FILE = "attendance_cache.csv"
CDN_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}


def clean(value):
    """Return a positive int attendance, or None if missing/zero/invalid."""
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def from_cdn(gid):
    r = requests.get(CDN_URL.format(gid=gid), headers=HEADERS, timeout=20)
    if r.status_code != 200:
        return None
    return clean(r.json().get("game", {}).get("attendance"))


def from_stats_v3(gid):
    from nba_api.stats.endpoints import boxscoresummaryv3

    ep = boxscoresummaryv3.BoxScoreSummaryV3(game_id=gid, timeout=30)
    info = ep.game_info.get_data_frame()
    if info.empty or "attendance" not in info.columns:
        return None
    return clean(info["attendance"].iloc[0])


def from_stats(gid):
    from nba_api.stats.endpoints import boxscoresummaryv2

    ep = boxscoresummaryv2.BoxScoreSummaryV2(game_id=gid, timeout=30)
    info = ep.game_info.get_data_frame()
    if info.empty or "ATTENDANCE" not in info.columns:
        return None
    return clean(info["ATTENDANCE"].iloc[0])


def fetch_attendance(gid):
    for fn in (from_cdn, from_stats_v3, from_stats):
        for attempt in range(3):
            try:
                val = fn(gid)
                if val:
                    return val
                break  # got a valid response with no attendance -> try next source
            except Exception:
                time.sleep(2 * (attempt + 1))  # network hiccup / throttling -> retry
    return None


def load_cache():
    if not os.path.exists(CACHE_FILE):
        return {}
    c = pd.read_csv(CACHE_FILE, dtype={"gameId": str})
    return dict(zip(c["gameId"], c["attendance"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="Games.csv")
    ap.add_argument("--output", default="Games_filled.csv")
    ap.add_argument("--since", type=int, default=None, help="earliest year to try")
    ap.add_argument("--limit", type=int, default=None, help="max requests this run")
    ap.add_argument("--sleep", type=float, default=0.7)
    ap.add_argument("--retry-zeros", action="store_true",
                    help="re-request games the cache marked as 'nothing found'")
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype={"gameId": str}, low_memory=False)
    df["_gid"] = df["gameId"].str.zfill(10)  # NBA ids are 10 digits with leading zeros
    df["_year"] = pd.to_datetime(df["gameDateTimeEst"], errors="coerce").dt.year

    todo = df[df["attendance"].isna()]
    if args.since:
        todo = todo[todo["_year"] >= args.since]
    todo = todo.sort_values("_year", ascending=False)  # newest first: most likely to work

    cache = load_cache()  # cache stores 0 for "asked, API had nothing"
    pending = [g for g in todo["_gid"] if g not in cache or (args.retry_zeros and not cache[g])]
    print(f"{len(todo)} null rows in scope, {len(pending)} still to request "
          f"({len(todo) - len(pending)} already cached)")

    new_file = not os.path.exists(CACHE_FILE)
    with open(CACHE_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["gameId", "attendance"])
        try:
            for i, gid in enumerate(pending, 1):
                if args.limit and i > args.limit:
                    break
                val = fetch_attendance(gid)
                cache[gid] = val or 0
                w.writerow([gid, val or 0])
                f.flush()
                if i % 100 == 0:
                    found = sum(1 for g in pending[:i] if cache.get(g))
                    print(f"  {i}/{len(pending)} requested, {found} with attendance")
                time.sleep(args.sleep)
        except KeyboardInterrupt:
            print("\nStopped by user - saving what we have so far...")

    # Merge: only fill nulls, never overwrite existing values, never write 0
    fill = df["_gid"].map(cache)
    fill = fill.where(fill > 0)
    df["attendance"] = df["attendance"].fillna(fill).astype("Int64")

    out = df.drop(columns=["_gid", "_year"])
    out.to_csv(args.output, index=False)
    remaining = out["attendance"].isna().sum()
    print(f"Saved {args.output}. Attendance still null: {remaining} of {len(out)}")


if __name__ == "__main__":
    main()
