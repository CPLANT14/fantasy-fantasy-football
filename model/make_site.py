# make_site.py: turns the model results in ./out into the small files the web page loads, written to ./site.
# Run it after fff_next.py. It does not change any predictions.
import json, pandas as pd, numpy as np, os, sys
import os; HERE=os.path.dirname(os.path.abspath(__file__)); out=os.path.join(HERE,'out'); site=os.path.join(HERE,'site'); os.makedirs(site,exist_ok=True)
# Load the run report (target season, cut week, calibration tables) and the predicted players + 99-scenario bundle.
rep=json.load(open(f'{out}/report.json'))
d=pd.read_pickle(f'{out}/next_players.pkl'); o=json.load(open(f'{out}/next_bundle_raw.json'))
# enc(): shrinks 99 outcome values to save space. Round to 0.1 points (x10 as integers), force them to never decrease, then store the first value and each step up from the one before (deltas).
def enc(grid):
    v=[int(round(x*10)) for x in grid]; v=[int(x) for x in np.maximum.accumulate(v)]; return [v[0]]+[v[i]-v[i-1] for i in range(1,99)]
# One row per player for next_meta.json: name, position, age, years of experience, last PPG (prior season, else the season before), and two null slots where ADP and ADP rank used to be.
rows=[]
for i,r in d.iterrows():
    ppg=r.p_ppg if pd.notna(r.p_ppg) else r.q_ppg
    ppg=round(float(ppg),1) if pd.notna(ppg) else None   # never write NaN: it is invalid JSON and breaks the page
    # outlook ADP/rank left null: the stats-only ADP model is not validated for a season with no real draft board, and the site shows no ADP column for the outlook year
    rows.append([r['name'],r.pos,round(float(r.age),1) if pd.notna(r.age) else None,int(r.exp) if pd.notna(r.exp) else 0,ppg,None,None])
# next_meta.json: season being projected, data cutoff, build date, the player rows, plus the calibration coverage and error-vs-naive tables the page shows.
meta=dict(target=int(rep['target']),through=f"{rep['latest_data']}",week=int(rep['W']),built=rep['built'][:10],rows=rows,
          calibration=rep['configs']['standard']['coverage_by_W'],error_vs_naive=rep['rmse_vs_naive_by_W'],n=len(rows))
# Write next_meta.json, then one next_<league>.json per scoring setup (player -> compressed 99 outcomes).
json.dump(meta,open(f'{site}/next_meta.json','w'),separators=(',',':'))
for cid,c in o['configs'].items():
    json.dump({p['name']+'|'+p['pos']:enc(p['grid']) for p in c['players']},open(f'{site}/next_{cid}.json','w'),separators=(',',':'))
# eligible_cur.json: the list of players who pass the filter for the current-season board; the page uses it to hide cut/retired players in the 2026 view (numbers there are not changed).
dc=pd.read_pickle(f'{out}/board_cur_players.pkl')
json.dump(sorted(set(dc['name']+'|'+dc.pos)),open(f'{site}/eligible_cur.json','w'),separators=(',',':'))
os.system(f'ls -la {site} | head -30; du -sh {site}')
