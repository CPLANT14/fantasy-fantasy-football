#!/bin/sh
# Downloads the public inputs into ./data (nflverse stats, players, rosters, draft, plus the site's scoring configs and replica ADP file).
set -e
cd "$(dirname "$0")"; mkdir -p data; cd data
for y in $(seq 2009 2026); do
  curl -sfL "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_$y.csv" -o s$y.csv || rm -f s$y.csv
done
curl -sfL https://github.com/nflverse/nflverse-data/releases/download/players/players.csv -o players.csv
curl -sfL https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv -o draft.csv
LATEST=$(ls s20*.csv | sed 's/s\(.*\).csv/\1/' | sort | tail -1)
curl -sfL "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_$LATEST.csv" -o ros$LATEST.csv
curl -sfL https://cplant14.github.io/fantasy-fantasy-football/configs_index.json -o configs_index.json
curl -sfL https://cplant14.github.io/fantasy-fantasy-football/replica.json -o replica.json
echo "data ready; latest season $LATEST"
