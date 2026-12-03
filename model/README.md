# Fantasy Fantasy Football: next-season outcome model

Live site: https://cplant14.github.io/fantasy-fantasy-football/

## What this does
One model that predicts next season's points per game, 99 outcome scenarios per player, from ANY amount of the current season (0 to 18 weeks played).
The newest year on the site (2027 right now) is a live outlook: prior season = current season through its last played week, plus the three seasons before it.

- Inputs: nflverse weekly player stats (QB/RB/WR/TE), players file (age, draft, status), current roster file, draft picks. Stats only: no news, depth chart, or market data.
- Training: for every season 2013-2025 and 14 cut weeks (0,1,2,3,4,5,6,7,8,10,12,14,16,18) the prior season is cut at that week. The cut week is a model input.
- Models: LightGBM per scoring component (completions, pass yds/TD/INT/first downs, sacks, carries, rush yds/TD/first downs, receptions, rec yds/TD/first downs, 2-pt, lost fumbles), scored under each league's settings (17 leagues + Reed's scoring, in data/configs_index.json).
- Calibration: out-of-season residuals by position x projection tier x games-of-history give the 99 scenarios. Coverage table is in out/report.json after a run (share of actuals below p1/p5/p10/p25/p50/p75/p90/p95/p99, by cut week).
- Replica ADP model: a model fit to the site's existing replica ADP (stats-only). Its output is NOT shown for the outlook year: with no real draft board to train against, the estimate is not validated (worst for older players with no draft stock), so make_site.py writes null ADP/rank into next_meta.json and the page shows no ADP column for that year.
- Player filter (who gets numbers): must be on a team's CURRENT roster with status ACT, RES (injured reserve), PUP, NWT, RSR, SUS, EXE, INA or TRD; cut, retired, practice squad (DEV) or not on any roster are dropped. And real production: 40+ PPR points over the last three seasons, or 15+ in the latest season. So injured players stay, players out of the league go.

## Re-run from scratch
```
pip install -r requirements.txt
sh fetch_data.sh          # public downloads into ./data
python fff_next.py        # trains, calibrates, writes ./out (report.json, next_bundle_raw.json, board_cur_bundle_raw.json, ...)
python make_site.py       # writes ./site (next_meta.json, next_<league>.json, eligible_cur.json)
```
Then copy the files in ./site (not index.html unless changed) to the repo root. Re-run weekly during the season; the script picks the latest week from the data. About 6-8 minutes on 1 CPU (LightGBM is set to n_jobs=1 on purpose: 2 threads was 60x slower on the small box).
If you run it somewhere with a short time limit, set FFF_BUDGET=1 and call it repeatedly; it caches finished steps in out/cache and exits with code 3 until done.

## Plain-English walkthrough (in the order it runs)
Every step is also commented in the code itself. Nothing below changes how the model behaves.

1. **fetch_data.sh** downloads the public inputs: weekly NFL player stats for every season, the players file (age, draft, rookie year), the current roster file, the draft history, and the site's league scoring settings and replica ADP.
2. **fff_next.py, load**: reads the weekly stats, keeps regular-season QB/RB/WR/TE, and cleans every stat into numbers. It finds the newest season and the last week played in it.
3. **Features**: for a season we want to predict, it summarizes each player's previous season (cut at a chosen week, so it can be partly played) and the two seasons before that, as per-game rates, plus age, experience, draft position and how many games of history exist.
4. **Training table**: it repeats step 3 for every past season 2013-2025 at 14 different cut weeks (0 to 18), and attaches what each player actually did that season. Only player-seasons with 1+ games are targets, so games played is not modeled.
5. **Training**: one LightGBM model per stat (completions, passing yards, rush TDs, and so on). Each is tested on seasons it never trained on (5 folds of seasons), which gives honest out-of-season predictions.
6. **Scoring**: predicted stats are multiplied by each league's scoring rules (17 leagues plus Reed's scoring) to get fantasy points per game.
7. **Calibration**: the honest misses (actual minus predicted) are grouped by position, projection tier and how much history a player has. Each group's spread of misses becomes that group's 99 outcome scenarios. The code also checks how often real results fell below each percentile on held-out seasons (the coverage table in out/report.json).
8. **Baseline**: compares the model's error to the naive guess "same PPG as last time".
9. **Replica ADP**: a stand-in model that imitates the site's old ADP from stats. It is not shown for the outlook year.
10. **Predict next season + player filter**: keeps players on a current roster (injured reserve counts, cut/retired/practice squad do not) with real recent production, predicts their stats, scores them, and attaches the 99 scenarios. Writes the files in ./out.
11. **make_site.py**: compresses those results into the small JSON files the page loads (./site). It writes null for outlook ADP and never writes NaN.
12. Copy the ./site files into the repo root. The page (index.html) reads them.

Where to look when something looks off: a wrong player list is the filter (step 10); a too-narrow or too-wide band is calibration (step 7); a missing stat for a player is the loading step (step 2).

## Files
- fff_next.py: data load, features, training, calibration, filter, predictions
- make_site.py: turns out/ into the files the site loads
- fetch_data.sh: downloads inputs
- index.html (repo root, not here): the page; reads next_meta.json, next_<league>.json, eligible_cur.json
- No secrets and no Reed row-level data live here.

## History
- 2026-12-03: partial-season model, 2027 outlook, roster-based player filter. The earlier 2026 board (1-bundle.json, hist_*.json, replica99.json) was built by older code that was lost in a workspace reset; those files are untouched.
- 2026-12-03 (later): fix next_meta.json writing NaN for a player with no PPG estimate (invalid JSON, broke the whole 2027 view on the live page); outlook ADP/rank now null (see above); page header rewritten to say exactly what the calibration covers: season PPG on player-seasons with 1+ games, games played not modeled.
- 2026-12-03 (notes): added plain-language comments to every step of fff_next.py, make_site.py and fetch_data.sh, and the walkthrough above. Comments only: the code parses to an identical syntax tree, and outputs were re-run and compared.
