import json, pandas as pd, numpy as np, os, sys
import os; HERE=os.path.dirname(os.path.abspath(__file__)); out=os.path.join(HERE,'out'); site=os.path.join(HERE,'site'); os.makedirs(site,exist_ok=True)
rep=json.load(open(f'{out}/report.json'))
d=pd.read_pickle(f'{out}/next_players.pkl'); o=json.load(open(f'{out}/next_bundle_raw.json'))
def enc(grid):
    v=[int(round(x*10)) for x in grid]; v=[int(x) for x in np.maximum.accumulate(v)]; return [v[0]]+[v[i]-v[i-1] for i in range(1,99)]
rows=[]
for i,r in d.iterrows():
    ppg=r.p_ppg if pd.notna(r.p_ppg) else r.q_ppg
    rows.append([r['name'],r.pos,round(float(r.age),1) if pd.notna(r.age) else None,int(r.exp) if pd.notna(r.exp) else 0,round(float(ppg),1),round(float(r.adp),1),int(r['rank'])])
meta=dict(target=int(rep['target']),through=f"{rep['latest_data']}",week=int(rep['W']),built=rep['built'][:10],rows=rows,
          calibration=rep['configs']['standard']['coverage_by_W'],error_vs_naive=rep['rmse_vs_naive_by_W'],n=len(rows))
json.dump(meta,open(f'{site}/next_meta.json','w'),separators=(',',':'))
for cid,c in o['configs'].items():
    json.dump({p['name']+'|'+p['pos']:enc(p['grid']) for p in c['players']},open(f'{site}/next_{cid}.json','w'),separators=(',',':'))
dc=pd.read_pickle(f'{out}/board_cur_players.pkl')
json.dump(sorted(set(dc['name']+'|'+dc.pos)),open(f'{site}/eligible_cur.json','w'),separators=(',',':'))
os.system(f'ls -la {site} | head -30; du -sh {site}')
