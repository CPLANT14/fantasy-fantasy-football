"""Next-season outcome model that works from ANY partial prior season (0..18 weeks).
Stage 1 (features): for target season T and cut week W, prior season T-1 is truncated to weeks<=W,
  plus full seasons T-2, T-3. Stage 2: component-rate models (out-of-season CV), per-scoring means,
  empirical residual quantiles (calibrated, out-of-season) -> 99 outcome scenarios.
Usage: python fff_next.py [--data DIR] [--out DIR]
"""
import sys, os, json, glob, argparse, time
import numpy as np, pandas as pd
import lightgbm as lgb

ap = argparse.ArgumentParser()
HERE = os.path.dirname(os.path.abspath(__file__))
ap.add_argument('--data', default=os.path.join(HERE, 'data'))
ap.add_argument('--out', default=os.path.join(HERE, 'out'))
ap.add_argument('--cfg', default=os.path.join(HERE, 'data', 'configs_index.json'))
ap.add_argument('--repl', default=os.path.join(HERE, 'data', 'replica.json'))
ap.add_argument('--fast', action='store_true')
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)

POS = ['QB', 'RB', 'WR', 'TE']
COMPS = ['cmp', 'pyd', 'ptd', 'pint', 'pfd', 'p2', 'sk', 'car', 'ryd', 'rtd', 'rfd', 'r2', 'rec', 'tgt', 'recyd', 'rectd', 'recfd', 'rec2', 'fuml']
MODEL_COMPS = [c for c in COMPS if c != 'tgt']
COL = dict(cmp='completions', pyd='passing_yards', ptd='passing_tds', pint='passing_interceptions', pfd='passing_first_downs',
           p2='passing_2pt_conversions', sk='sacks_suffered', car='carries', ryd='rushing_yards', rtd='rushing_tds',
           rfd='rushing_first_downs', r2='rushing_2pt_conversions', rec='receptions', tgt='targets', recyd='receiving_yards',
           rectd='receiving_tds', recfd='receiving_first_downs', rec2='receiving_2pt_conversions')

# ---------------- load weekly ----------------
frames = []
usecols = ['player_id', 'player_display_name', 'position', 'season', 'week', 'season_type', 'team', 'target_share', 'wopr', 'fantasy_points_ppr',
           'sack_fumbles_lost', 'rushing_fumbles_lost', 'receiving_fumbles_lost'] + list(COL.values())
for f in sorted(glob.glob(f'{A.data}/s20*.csv')):
    d = pd.read_csv(f, usecols=lambda c: c in usecols, low_memory=False)
    frames.append(d)
W = pd.concat(frames, ignore_index=True)
W = W[(W.season_type == 'REG') & W.position.isin(POS)].copy()
for k, c in COL.items():
    W[k] = pd.to_numeric(W[c], errors='coerce').fillna(0).astype('float32')
W['fuml'] = (W[['sack_fumbles_lost', 'rushing_fumbles_lost', 'receiving_fumbles_lost']].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)).astype('float32')
W['ppr'] = pd.to_numeric(W.fantasy_points_ppr, errors='coerce').fillna(0).astype('float32')
W['tshare'] = pd.to_numeric(W.target_share, errors='coerce').astype('float32')
W['wopr'] = pd.to_numeric(W.wopr, errors='coerce').astype('float32')
W['g'] = 1.0
W = W[['player_id', 'player_display_name', 'position', 'season', 'week', 'team'] + COMPS + ['ppr', 'tshare', 'wopr', 'g']]
CUR = int(W.season.max())
CUR_W = int(W[W.season == CUR].week.max())
log('weekly rows', len(W), 'latest season', CUR, 'latest week', CUR_W)

P = pd.read_csv(f'{A.data}/players.csv', usecols=['gsis_id', 'birth_date', 'rookie_season', 'last_season', 'status', 'draft_round', 'draft_pick', 'latest_team'])
P = P.drop_duplicates('gsis_id').set_index('gsis_id')
birth = pd.to_datetime(P.birth_date, errors='coerce')

_ros = pd.read_csv(f'{A.data}/ros{CUR}.csv', low_memory=False, usecols=['gsis_id', 'week', 'status'])
ROSTER = _ros.sort_values('week').drop_duplicates('gsis_id', keep='last').set_index('gsis_id').status
# position per player-season = most common
pos_map = W.groupby(['player_id', 'season']).position.agg(lambda s: s.mode().iat[0]).rename('pos')
name_map = W.sort_values(['season', 'week']).groupby('player_id').player_display_name.last()

def agg(df, key=['player_id', 'season']):
    s = df.groupby(key)[COMPS + ['ppr', 'g']].sum()
    s['tshare'] = df.groupby(key).tshare.mean()
    s['wopr'] = df.groupby(key).wopr.mean()
    return s

FULL = agg(W)
PART = {}
def part(w):
    if w not in PART:
        PART[w] = agg(W[W.week <= w]) if w > 0 else None
    return PART[w]

def rates(s, pref):
    g = s.g.replace(0, np.nan)
    o = pd.DataFrame(index=s.index)
    for c in COMPS:
        o[f'{pref}_{c}'] = s[c] / g
    o[f'{pref}_ppg'] = s.ppr / g
    o[f'{pref}_g'] = s.g
    o[f'{pref}_ts'] = s.tshare
    o[f'{pref}_wopr'] = s.wopr
    o[f'{pref}_pts'] = s.ppr
    return o

def build(T, w, fullprior=False):
    """features for target season T with prior season T-1 cut at week w."""
    parts = []
    p1 = part(w) if not fullprior else FULL
    if p1 is not None:
        x = p1.xs(T - 1, level='season') if (T - 1) in p1.index.get_level_values('season') else None
    else:
        x = None
    f2 = FULL.xs(T - 2, level='season') if (T - 2) in FULL.index.get_level_values('season') else None
    f3 = FULL.xs(T - 3, level='season') if (T - 3) in FULL.index.get_level_values('season') else None
    ids = set()
    for z in (x, f2, f3):
        if z is not None: ids |= set(z.index)
    ids = sorted(ids)
    df = pd.DataFrame(index=pd.Index(ids, name='player_id'))
    if x is not None: df = df.join(rates(x, 'p'))
    if f2 is not None: df = df.join(rates(f2, 'q'))
    if f3 is not None:
        r3 = rates(f3, 'r')[['r_ppg', 'r_g', 'r_ts']]
        df = df.join(r3)
    for c in ['p_g', 'q_g', 'r_g']:
        if c not in df: df[c] = np.nan
    df['p_g'] = df.p_g.fillna(0); df['q_g'] = df.q_g.fillna(0); df['r_g'] = df.r_g.fillna(0)
    df['W'] = w
    df['p_frac'] = df.p_g / max(w, 1) if w > 0 else np.nan
    df['info'] = df.p_g + 0.5 * df.q_g + 0.25 * df.r_g
    df['T'] = T
    # position: latest known
    pp = pos_map.reset_index()
    pp = pp[pp.season.isin([T - 1, T - 2, T - 3])].sort_values('season').groupby('player_id').pos.last()
    df['pos'] = pp.reindex(df.index)
    df['age'] = (pd.Timestamp(f'{T}-09-01') - birth.reindex(df.index)).dt.days / 365.25
    rs = P.rookie_season.reindex(df.index)
    df['exp'] = T - rs
    df['dpick'] = pd.to_numeric(P.draft_pick.reindex(df.index), errors='coerce').fillna(300)
    df['dround'] = pd.to_numeric(P.draft_round.reindex(df.index), errors='coerce').fillna(8)
    df = df[df.pos.isin(POS)]
    df = df[df['info'] > 0]
    df['pos_c'] = df.pos.map({p: i for i, p in enumerate(POS)})
    return df.reset_index()

WS_TRAIN = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18] if not A.fast else [0, 3, 8, 14, 18]
TS = list(range(2013, CUR))   # seasons with a full actual outcome
TS = [t for t in TS if t <= 2025]

# targets
act = FULL.copy()
act = act[act.g >= 1]
def targets_for(T):
    a = act.xs(T, level='season')
    o = pd.DataFrame(index=a.index)
    for c in COMPS: o['y_' + c] = a[c] / a.g
    o['y_ppr'] = a.ppr / a.g
    o['y_g'] = a.g
    return o

import pickle
os.makedirs(f'{A.out}/cache', exist_ok=True)
def budget():
    if os.environ.get('FFF_BUDGET') and time.time() - t0 > 95:
        log('budget reached, rerun to continue'); sys.exit(3)
rows = []
_trp = f'{A.out}/cache/tr.pkl'
for T in (TS if not os.path.exists(_trp) else []):
    y = targets_for(T)
    for w in WS_TRAIN:
        d = build(T, w)
        d = d.merge(y.reset_index(), on='player_id', how='inner')
        rows.append(d)
if os.path.exists(_trp): TR = pd.read_pickle(_trp)
else:
    TR = pd.concat(rows, ignore_index=True); TR.to_pickle(_trp)
log('train rows', len(TR))
FEATS = [c for c in TR.columns if c[:2] in ('p_', 'q_', 'r_') or c in ('W', 'age', 'exp', 'dpick', 'dround', 'pos_c', 'info')]
log('features', len(FEATS))

# ---------------- components model with season-grouped CV ----------------
folds = {}
seasons = sorted(TR['T'].unique())
fold_of = {s: i % 5 for i, s in enumerate(seasons)}
TR['fold'] = TR['T'].map(fold_of)
params = dict(n_estimators=250 if not A.fast else 60, learning_rate=0.05, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.7, reg_lambda=5.0, n_jobs=1, max_bin=127, verbose=-1)
OOS = pd.DataFrame(index=TR.index)
MODELS = {}
for c in MODEL_COMPS:
    _cp = f'{A.out}/cache/comp_{c}.pkl'
    if os.path.exists(_cp):
        OOS[c], MODELS[c] = pickle.load(open(_cp, 'rb')); continue
    budget()
    oo = np.zeros(len(TR))
    for k in range(5):
        tr = TR.fold != k
        m = lgb.LGBMRegressor(**params).fit(TR.loc[tr, FEATS], TR.loc[tr, 'y_' + c])
        oo[~tr.values] = m.predict(TR.loc[~tr, FEATS])
    OOS[c] = np.clip(oo, 0, None)
    MODELS[c] = lgb.LGBMRegressor(**params).fit(TR[FEATS], TR['y_' + c])
    pickle.dump((OOS[c], MODELS[c]), open(_cp, 'wb'))
    log('comp', c, 'oos rmse', float(np.sqrt(np.mean((OOS[c] - TR['y_' + c]) ** 2))))

# ---------------- scoring ----------------
cfgs = json.load(open(A.cfg))['configs']
cfgs = [dict(config_id=x['config_id'], label=x['label'], settings=x['settings']) for x in cfgs]
cfgs.append(dict(config_id='reed', label="Reed's scoring", settings=dict(pass_yd=0.05, pass_td=4.0, pass_int=-1.0, sack=-0.5, rec=1.0, bonus_rec_te=0.5,
                                                                   rec_yd=0.1, rec_td=6.0, rush_yd=0.1, rush_td=6.0, fum_lost=-2.0, pass_2pt=2.0, rush_2pt=2.0, rec_2pt=2.0)))
KEY = dict(pass_yd='pyd', pass_td='ptd', pass_int='pint', pass_cmp='cmp', pass_fd='pfd', pass_2pt='p2', sack='sk', rush_att='car', rush_yd='ryd',
           rush_td='rtd', rush_fd='rfd', rush_2pt='r2', rec='rec', rec_yd='recyd', rec_td='rectd', rec_fd='recfd', rec_2pt='rec2', fum_lost='fuml')
def score(df, pos, s, pref=''):
    out = np.zeros(len(df))
    for k, v in s.items():
        if k in KEY: out += v * df[pref + KEY[k]].values
    out += s.get('bonus_rec_rb', 0) * (pos == 'RB').values * df[pref + 'rec'].values
    out += s.get('bonus_rec_te', 0) * (pos == 'TE').values * df[pref + 'rec'].values
    out += s.get('bonus_rec_wr', 0) * (pos == 'WR').values * df[pref + 'rec'].values
    return out

# ---------------- calibration cells ----------------
TIERS = 6
def tier_edges(mu, pos):
    e = {}
    for p in POS:
        m = mu[(pos == p).values]
        e[p] = np.quantile(m, np.linspace(0, 1, TIERS + 1)[1:-1])
    return e
def cell_ids(mu, pos, info, edges):
    t = np.zeros(len(mu), int)
    for p in POS:
        mk = (pos == p).values
        t[mk] = np.searchsorted(edges[p], mu[mk])
    ib = np.digitize(info, [4, 10, 20])
    return t, ib
QL = np.arange(1, 100) / 100.0
MINN = 150
def residual_table(res, pos, t, ib):
    """returns dict[(pos,tier,ib)] -> 99 quantiles, with fallbacks to (pos,tier)"""
    tab = {}
    for p in POS:
        mp = (pos == p).values
        for ti in range(TIERS):
            mt = mp & (t == ti)
            base = np.quantile(res[mt], QL) if mt.sum() >= 30 else np.quantile(res[mp], QL)
            tab[(p, ti, -1)] = base
            for b in range(4):
                mm = mt & (ib == b)
                tab[(p, ti, b)] = np.quantile(res[mm], QL) if mm.sum() >= MINN else base
    return tab
def apply_table(tab, mu, pos, t, ib):
    out = np.zeros((len(mu), 99))
    for i in range(len(mu)):
        out[i] = np.clip(mu[i] + tab[(pos.iat[i], t[i], ib[i])], 0, None)
    return out

pos_tr = TR.pos
CAL = {}
report = {'built': pd.Timestamp.utcnow().isoformat(), 'latest_data': f'{CUR} week {CUR_W}', 'rows': int(len(TR)), 'configs': {}}
for cf in cfgs:
    cid = cf['config_id']; s = cf['settings']
    mu_oos = score(OOS, pos_tr, s)
    act_ = score(TR.rename(columns={'y_' + c: c for c in COMPS}), pos_tr, s)
    res = act_ - mu_oos
    edges = tier_edges(mu_oos, pos_tr)
    t, ib = cell_ids(mu_oos, pos_tr, TR['info'].values, edges)
    # honest coverage: for each held-out season use table built from other seasons
    cover = {w: [] for w in (0, 1, 3, 8, 12, 14, 18)}
    allcov = []
    for T in seasons:
        mk = (TR['T'] == T).values
        tab = residual_table(res[~mk], pos_tr[~mk], t[~mk], ib[~mk])
        g = apply_table(tab, mu_oos[mk], pos_tr[mk], t[mk], ib[mk])
        a = act_[mk]
        below = (a[:, None] <= g).astype(float)  # actual <= quantile
        ww = TR.loc[mk, 'W'].values
        allcov.append(np.stack([(a[:, None] >= g).mean(0)], 0)[0])  # share actual >= q
        for w in cover:
            m2 = ww == w
            if m2.sum(): cover[w].append(((a[m2][:, None] < g[m2]).sum(0), m2.sum()))
    # share of actuals below each quantile level
    belowshare = {}
    for w in cover:
        n = sum(x[1] for x in cover[w]); b = sum(x[0] for x in cover[w])
        belowshare[w] = (b / n).tolist() if n else None  # share a < q (strict)
    lv = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    report['configs'][cid] = {'coverage_by_W': {str(w): {str(l): round(belowshare[w][l - 1] * 100, 1) for l in lv} for w in belowshare if belowshare[w]},
                              'mae_mean': float(np.mean(np.abs(res)))}
    CAL[cid] = dict(edges=edges, tab=residual_table(res, pos_tr, t, ib))
    log('calibrated', cid, 'cov W=8', report['configs'][cid]['coverage_by_W'].get('8'))
# pooled overall coverage (std config)
json.dump(report, open(f'{A.out}/report.json', 'w'), indent=1, default=str)

# ---------------- baselines (out-of-season) ----------------
base_rmse = {}
for w in (0, 1, 3, 6, 12, 18):
    mk = (TR.W == w).values
    y = TR.loc[mk, 'y_ppr'].values
    mu = score(OOS[mk], pos_tr[mk], dict(rec=1, rec_yd=.1, rec_td=6, rush_yd=.1, rush_td=6, pass_yd=.04, pass_td=4, pass_int=-1, fum_lost=-2))
    # PPR scoring (approx) vs naive prior ppg
    naive = TR.loc[mk, 'p_ppg'].fillna(TR.loc[mk, 'q_ppg']).fillna(TR.loc[mk, 'r_ppg']).fillna(0).values
    base_rmse[w] = dict(model=float(np.sqrt(np.mean((mu - y) ** 2))), naive_prior_ppg=float(np.sqrt(np.mean((naive - y) ** 2))))
report['rmse_vs_naive_by_W'] = base_rmse
json.dump(report, open(f'{A.out}/report.json', 'w'), indent=1, default=str)
log('baselines', base_rmse)

# ---------------- ADP replica model (target = existing replica ADP) ----------------
REP = json.load(open(A.repl))
import re, unicodedata
def nk(n): return re.sub(r'[^a-z]', '', unicodedata.normalize('NFKD', n).lower().replace(' jr', '').replace(' iii', '').replace(' ii', ''))
adp_rows = []
for sea, lst in REP['D'].items():
    for r in lst: adp_rows.append((int(sea), nk(r[0]) + '|' + r[1], r[5]))
ADP = pd.DataFrame(adp_rows, columns=['T', 'nk', 'adp'])
def addnk(df):
    df['nk'] = [nk(name_map.get(i, '')) + '|' + p for i, p in zip(df.player_id, df.pos)]
    return df
adp_rows_ = []
for T in range(2013, 2027):
    for w in WS_TRAIN:
        d = build(T, w); d = addnk(d)
        d = d.merge(ADP[ADP['T'] == T], on=['T', 'nk'], how='inner')
        adp_rows.append(None); adp_rows_.append(d)
AD = pd.concat(adp_rows_, ignore_index=True)
AD['ly'] = np.log(AD.adp.clip(1, 400))
log('adp rows', len(AD))
adp_oos = np.zeros(len(AD)); af = AD['T'].map({s: i % 5 for i, s in enumerate(sorted(AD['T'].unique()))})
for k in range(5):
    m = lgb.LGBMRegressor(**params).fit(AD.loc[af != k, FEATS], AD.loc[af != k, 'ly'])
    adp_oos[(af == k).values] = m.predict(AD.loc[af == k, FEATS])
report['adp_replica_rank_corr_oos'] = float(pd.Series(adp_oos).corr(AD.ly, method='spearman'))
ADPM = lgb.LGBMRegressor(**params).fit(AD[FEATS], AD.ly)
log('adp spearman oos', report['adp_replica_rank_corr_oos'])

# ---------------- predict next season ----------------
def predict_next(T, w, out_dir):
    d = build(T, w, fullprior=False)
    # eligibility: active recently, material production
    last = P.last_season.reindex(d.player_id).values
    d = d[(last >= T - 2) | pd.isna(last)].copy()
    # roster test: still on a team's CURRENT roster (injured reserve counts as in the league; cut, retired, practice squad, or not on any roster does not)
    rs_ = ROSTER.reindex(d.player_id).values
    d['status'] = rs_
    d = d[pd.Series(rs_, index=d.index).isin(['ACT', 'RES', 'PUP', 'NWT', 'RSR', 'SUS', 'EXE', 'INA', 'TRD'])].copy()
    # production test: real production in the last three seasons (so an injured player who missed 1-2 seasons still counts)
    pts3 = d[['p_pts', 'q_pts']].fillna(0).sum(axis=1) + (d.r_ppg.fillna(0) * d.r_g)
    d = d[(pts3 >= 40) | (d.p_pts.fillna(0) >= 15)].copy()
    d = d.reset_index(drop=True)
    d['name'] = d.player_id.map(name_map)
    C = pd.DataFrame({c: np.clip(MODELS[c].predict(d[FEATS]), 0, None) for c in MODEL_COMPS})
    ly = ADPM.predict(d[FEATS]); d['adp'] = np.exp(ly)
    d['rank'] = d.adp.rank(method='first').astype(int)
    out = {'configs': {}}
    for cf in cfgs:
        cid = cf['config_id']
        mu = score(C, d.pos, cf['settings'])
        cal = CAL[cid]
        t, ib = cell_ids(mu, d.pos, d['info'].values, cal['edges'])
        grid = apply_table(cal['tab'], mu, d.pos, t, ib)
        out['configs'][cid] = dict(label=cf['label'], players=[dict(name=d.name[i], pos=d.pos[i], age=round(float(d.age[i]), 1) if pd.notna(d.age[i]) else None,
                                                                       grid=[round(float(x), 1) for x in grid[i]]) for i in range(len(d))])
    return d, out

if __name__ == '__main__':
    target = CUR + 1
    wcut = CUR_W if CUR_W < 18 else 18
    d, out = predict_next(target, wcut, A.out)
    d.to_pickle(f'{A.out}/next_players.pkl')
    json.dump(out, open(f'{A.out}/next_bundle_raw.json', 'w'))
    d6, o6 = predict_next(CUR if CUR_W >= 0 else CUR, 18, A.out)   # current-season preseason-style board (prior = full previous season), eligibility filtered
    d6.to_pickle(f'{A.out}/board_cur_players.pkl'); json.dump(o6, open(f'{A.out}/board_cur_bundle_raw.json', 'w'))
    pickle.dump(FEATS, open(f'{A.out}/cache/feats.pkl', 'wb'))
    report['target'] = target; report['W'] = wcut; report['n_players'] = int(len(d))
    json.dump(report, open(f'{A.out}/report.json', 'w'), indent=1, default=str)
    log('done', target, wcut, len(d))
