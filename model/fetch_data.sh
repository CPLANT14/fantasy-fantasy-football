#!/bin/sh
# Downloads the public inputs into ./data (nflverse stats, players, rosters, draft, plus the site's scoring configs and replica ADP file).
# STEP A of the pipeline: download the public inputs. Nothing here is private; it needs only internet access.
set -e
cd "$(dirname "$0")"; mkdir -p data; cd data
# 1) Weekly player stats, one file per season 2009..2026 (nflverse). Seasons that do not exist yet are skipped (the failed download is deleted).
for y in $(seq 2009 2026); do
  curl -sfL "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_$y.csv" -o s$y.csv || rm -f s$y.csv
done
# 2) Player info (birth date, draft pick, rookie year, status) and the draft history.
curl -sfL https://github.com/nflverse/nflverse-data/releases/download/players/players.csv -o players.csv
curl -sfL https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv -o draft.csv
# 3) Newest season found above, and its roster file (who is on which team right now, incl. injured reserve). Used by the player filter.
LATEST=$(ls s20*.csv | sed 's/s\(.*\).csv/\1/' | sort | tail -1)
curl -sfL "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_$LATEST.csv" -o ros$LATEST.csv
# 4) The site's own league scoring settings (17 leagues) and the replica ADP file, copied from the live site.
curl -sfL https://cplant14.github.io/fantasy-fantasy-football/configs_index.json -o configs_index.json
curl -sfL https://cplant14.github.io/fantasy-fantasy-football/replica.json -o replica.json
echo "data ready; latest season $LATEST"
