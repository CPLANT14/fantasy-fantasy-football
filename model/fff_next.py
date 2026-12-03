"""Next-season outcome model that works from ANY partial prior season (0..18 weeks).
Stage 1 (features): for target season T and cut week W, prior season T-1 is truncated to weeks<=W,
  plus full seasons T-2, T-3. Stage 2: component-rate models (out-of-season CV), per-scoring means,
  empirical residual quantiles (calibrated, out-of-season) -> 99 outcome scenarios.
Usage: python fff_next.py [--data DIR] [--out DIR]
"""
# =====================================================================
# HOW THIS SCRIPT IS ORGANIZED (read top to bottom, it runs in this order)
#  STEP 0  Settings and constants: what the stat columns are called.
#  STEP 1  Load the weekly NFL stats (nflverse), keep regular-season QB/RB/WR/TE.
#  STEP 2  Load player info (age, draft, status) and the CURRENT roster file.
#  STEP 3  Build "features": for a target season T, summarize the player's
#          last three seasons (the most recent one possibly only partly played).
#  STEP 4  Build the training table: many past seasons x many "cut weeks".
#  STEP 5  Train one model per stat (completions, passing yards, rush TDs, ...).
#          Each is scored on seasons it never saw (out-of-season testing).
#  STEP 6  Turn predicted stats into fantasy points under each league's scoring.
#  STEP 7  Calibration: measure how wrong the model was on unseen seasons and
#          use those errors to build 99 outcome scenarios (1st to 99th percentile).
#  STEP 8  Baseline check: is the model better than "just use last year's PPG"?
#  STEP 9  Replica ADP model (a stand-in for draft position; NOT shown for the
#          newest outlook year, see make_site.py).
#  STEP 10 Predict the next season: player filter, stat predictions, scoring,
#          calibration into 99 outcomes. Write files into the out folder.
# No news, depth charts, or betting/market data are used. Stats only.
# =====================================================================
import sys, os, json, glob, argparse, time
import numpy as np, pandas as pd
import lightgbm as lgb

# STEP 0: command-line settings. Defaults point at ./data (inputs) and ./out (results).
# --fast trains smaller/fewer models for a quick test run (numbers will differ).
ap = argparse.ArgumentParser()
HERE = os.path.dirname(os.path.abspath(__file__))
ap.add_argument('--data', default=os.path.join(HERE, 'data'))
ap.add_argument('--out', default=os.path.join(HERE, 'out'))
ap.add_argument('--cfg', default=os.path.join(HERE, 'data', 'configs_index.json'))
ap.add_argument('--repl', default=os.path.join(HERE, 'data', 'replica.json'))
ap.add_argument('--fast', action='store_true')
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
# Small timer + logger so each step prints how many seconds into the run it is.
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)

# Constants.
# POS: the four positions modeled.
# COMPS: the stat "components" we predict per game. Fantasy points are built from
#  these, so one set of predictions can be scored under any league's rules.
#  cmp=completions pyd=pass yds ptd=pass TDs pint=interceptions pfd=pass first downs
#  p2=2-pt passes sk=sacks car=carries ryd=rush yds rtd=rush TDs rfd=rush first downs
#  r2=2-pt runs rec=receptions tgt=targets recyd=rec yds rectd=rec TDs recfd=rec first downs
#  rec2=2-pt catches fuml=fumbles lost
# MODEL_COMPS: all of them except targets (targets are an input, not scored).
# COL: maps our short names to the column names in the nflverse files.
POS = ['QB', 'RB', 'WR', 'TE']
COMPS = ['cmp', 'pyd', 'ptd', 'pint', 'pfd', 'p2', 'sk', 'car', 'ryd', 'rtd', 'rfd', 'r2', 'rec', 'tgt', 'recyd', 'rectd', 'recfd', 'rec2', 'fuml']
MODEL_COMPS = [c for c in COMPS if c != 'tgt']
COL = dict(cmp='completions', pyd='passing_yards', ptd='passing_tds', pint='passing_interceptions', pfd='passing_first_downs',
           p2='passing_2pt_conversions', sk='sacks_suffered', car='carries', ryd='rushing_yards', rtd='rushing_tds',
           rfd='rushing_first_downs', r2='rushing_2pt_conversions', rec='receptions', tgt='targets', recyd='receiving_yards',
           rectd='receiving_tds', recfd='receiving_first_downs', rec2='receiving_2pt_conversions')

# ---------------- load weekly ----------------
# STEP 1: load weekly stats. Read every season file (s2009.csv ... latest) and stack them.
frames = []
usecols = ['player_id', 'player_display_name', 'position', 'season', 'week', 'season_type', 'team', 'target_share', 'wopr', 'fantasy_points_ppr',
           'sack_fumbles_lost', 'rushing_fumbles_lost', 'receiving_fumbles_lost'] + list(COL.values())
for f in sorted(glob.glob(f'{A.data}/s20*.csv')):
    d = pd.read_csv(f, usecols=lambda c: c in usecols, low_memory=False)
    frames.append(d)
# Keep regular-season rows for QB/RB/WR/TE only (playoffs and other positions are ignored).
W = pd.concat(frames, ignore_index=True)
W = W[(W.season_type == 'REG') & W.position.isin(POS)].copy()
# Turn each stat column into a clean number (missing -> 0). Fumbles lost = sack + rush + receiving fumbles lost.
for k, c in COL.items():
    W[k] = pd.to_numeric(W[c], errors='coerce').fillna(0).astype('float32')
W['fuml'] = (W[['sack_fumbles_lost', 'rushing_fumbles_lost', 'receiving_fumbles_lost']].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)).astype('float32')
W['ppr'] = pd.to_numeric(W.fantasy_points_ppr, errors='coerce').fillna(0).astype('float32')
W['tshare'] = pd.to_numeric(W.target_share, errors='coerce').astype('float32')
W['wopr'] = pd.to_numeric(W.wopr, errors='coerce').astype('float32')
# g = 1 game played per weekly row; summing g gives games played in a season.
W['g'] = 1.0
W = W[['player_id', 'player_display_name', 'position', 'season', 'week', 'team'] + COMPS + ['ppr', 'tshare', 'wopr', 'g']]
# CUR = newest season in the data (2026 now). CUR_W = last week played in it. These drive the 'partial season' mode.
CUR = int(W.season.max())
CUR_W = int(W[W.season == CUR].week.max())
log('weekly rows', len(W), 'latest season', CUR, 'latest week', CUR_W)

# STEP 2: player info file: birth date, rookie year, draft round/pick, status. One row per player id.
P = pd.read_csv(f'{A.data}/players.csv', usecols=['gsis_id', 'birth_date', 'rookie_season', 'last_season', 'status', 'draft_round', 'draft_pick', 'latest_team'])
P = P.drop_duplicates('gsis_id').set_index('gsis_id')
birth = pd.to_datetime(P.birth_date, errors='coerce')

# Current-season roster file: take each player's LATEST roster status (ACT, RES=injured reserve, DEV=practice squad, CUT, RET ...). Used by the player filter in STEP 10.
_ros = pd.read_csv(f'{A.data}/ros{CUR}.csv', low_memory=False, usecols=['gsis_id', 'week', 'status'])
ROSTER = _ros.sort_values('week').drop_duplicates('gsis_id', keep='last').set_index('gsis_id').status
# position per player-season = most common
# Each player's position per season (the most common one he was listed at) and his display name.
pos_map = W.groupby(['player_id', 'season']).position.agg(lambda s: s.mode().iat[0]).rename('pos')
name_map = W.sort_values(['season', 'week']).groupby('player_id').player_display_name.last()

# STEP 3: features. agg() adds up a player's stats over whatever rows it is given (a season, or only the first W weeks of one).
def agg(df, key=['player_id', 'season']):
    s = df.groupby(key)[COMPS + ['ppr', 'g']].sum()
    s['tshare'] = df.groupby(key).tshare.mean()
    s['wopr'] = df.groupby(key).wopr.mean()
    return s

# FULL = full-season totals. part(w) = totals using only weeks 1..w of each season (cached), which is how we mimic 'a season in progress'.
FULL = agg(W)
PART = {}
def part(w):
    if w not in PART:
        PART[w] = agg(W[W.week <= w]) if w > 0 else None
    return PART[w]

# rates() converts totals into PER-GAME rates (stat / games played) and also keeps games played, target share and WOPR. pref labels the season: p_=prior season, q_=two seasons back, r_=three back.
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

# build(): the feature table for predicting target season T, as if we only knew
# the prior season (T-1) through week w, plus full seasons T-2 and T-3.
#  - p_* features: prior season through week w (w=0 means no games of it known)
#  - q_*: season T-2 (full).  r_*: season T-3 (full, fewer columns).
#  - W: the cut week. p_frac: share of those weeks the player actually played.
#  - info: how much history we have = games in p + half of q + quarter of r.
#    (Used later to pick how wide the uncertainty should be.)
#  - age on Sept 1 of T, years of experience, draft pick/round (undrafted = 300 / 8).
# Players with no history at all (info=0) and non-QB/RB/WR/TE are dropped.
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

# STEP 4: the cut weeks used for training. The model sees the same player at many points of the prior season, so one model serves 0 to 18 weeks of data. TS = seasons 2013 to 2025, each with a full real outcome to learn from.
WS_TRAIN = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18] if not A.fast else [0, 3, 8, 14, 18]
TS = list(range(2013, CUR))   # seasons with a full actual outcome
TS = [t for t in TS if t <= 2025]

# targets
# Targets = what actually happened in season T, per game. Only player-seasons with 1+ games count (games played is NOT modeled: a player who missed the whole year has no target row). y_ppr = PPR points per game (used for the baseline check).
act = FULL.copy()
act = act[act.g >= 1]
def targets_for(T):
    a = act.xs(T, level='season')
    o = pd.DataFrame(index=a.index)
    for c in COMPS: o['y_' + c] = a[c] / a.g
    o['y_ppr'] = a.ppr / a.g
    o['y_g'] = a.g
    return o

# Caching: the training table and each trained model are saved in out/cache so a rerun skips finished work. budget() lets you run in short slices (FFF_BUDGET=1) on a limited machine.
import pickle
os.makedirs(f'{A.out}/cache', exist_ok=True)
def budget():
    if os.environ.get('FFF_BUDGET') and time.time() - t0 > 95:
        log('budget reached, rerun to continue'); sys.exit(3)
# Build the training table: for every target season x every cut week, build features and attach what the player really did in that season.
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
# FEATS = the columns the models are allowed to look at (prior-season rates, age, experience, draft, cut week, info).
FEATS = [c for c in TR.columns if c[:2] in ('p_', 'q_', 'r_') or c in ('W', 'age', 'exp', 'dpick', 'dround', 'pos_c', 'info')]
log('features', len(FEATS))

# ---------------- components model with season-grouped CV ----------------
# STEP 5: training. Seasons are dealt into 5 folds. For each stat, 5 models are trained, each leaving one fold of SEASONS out, then predicting that fold. These 'out-of-season' predictions (OOS) are honest: the model never saw those seasons. A final model per stat is then trained on everything and used for the real predictions.
folds = {}
seasons = sorted(TR['T'].unique())
fold_of = {s: i % 5 for i, s in enumerate(seasons)}
TR['fold'] = TR['T'].map(fold_of)
# LightGBM (gradient boosted trees) settings. Small, regularized trees; n_jobs=1 on purpose (more threads was far slower on the small machine).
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
# STEP 6: scoring. Load each league's scoring settings (17 leagues from configs_index.json) and add Reed's scoring. Reed's rules are defined right here in code, not read from a file.
cfgs = json.load(open(A.cfg))['configs']
cfgs = [dict(config_id=x['config_id'], label=x['label'], settings=x['settings']) for x in cfgs]
cfgs.append(dict(config_id='reed', label="Reed's scoring", settings=dict(pass_yd=0.05, pass_td=4.0, pass_int=-1.0, sack=-0.5, rec=1.0, bonus_rec_te=0.5,
                                                                   rec_yd=0.1, rec_td=6.0, rush_yd=0.1, rush_td=6.0, fum_lost=-2.0, pass_2pt=2.0, rush_2pt=2.0, rec_2pt=2.0)))
# KEY maps a scoring-rule name (e.g. pass_td) to the stat component it multiplies (ptd).
KEY = dict(pass_yd='pyd', pass_td='ptd', pass_int='pint', pass_cmp='cmp', pass_fd='pfd', pass_2pt='p2', sack='sk', rush_att='car', rush_yd='ryd',
           rush_td='rtd', rush_fd='rfd', rush_2pt='r2', rec='rec', rec_yd='recyd', rec_td='rectd', rec_fd='recfd', rec_2pt='rec2', fum_lost='fuml')
# score(): fantasy points per game = sum of (points per unit x predicted stat), plus per-position reception bonuses (e.g. TE premium).
def score(df, pos, s, pref=''):
    out = np.zeros(len(df))
    for k, v in s.items():
        if k in KEY: out += v * df[pref + KEY[k]].values
    out += s.get('bonus_rec_rb', 0) * (pos == 'RB').values * df[pref + 'rec'].values
    out += s.get('bonus_rec_te', 0) * (pos == 'TE').values * df[pref + 'rec'].values
    out += s.get('bonus_rec_wr', 0) * (pos == 'WR').values * df[pref + 'rec'].values
    return out

# ---------------- calibration cells ----------------
# STEP 7: calibration. Idea: take the model's honest out-of-season misses (actual minus predicted points) and reuse their spread as the uncertainty for new predictions.
TIERS = 6
# tier_edges(): splits each position's predictions into 6 equal-size tiers (low to high projection) so stars and bench players get their own spread.
def tier_edges(mu, pos):
    e = {}
    for p in POS:
        m = mu[(pos == p).values]
        e[p] = np.quantile(m, np.linspace(0, 1, TIERS + 1)[1:-1])
    return e
# cell_ids(): puts each player in a cell = (position, tier, history bucket). History buckets use info cut at 4, 10, 20, so a player with little history gets a wider spread.
def cell_ids(mu, pos, info, edges):
    t = np.zeros(len(mu), int)
    for p in POS:
        mk = (pos == p).values
        t[mk] = np.searchsorted(edges[p], mu[mk])
    ib = np.digitize(info, [4, 10, 20])
    return t, ib
# QL = the 99 percent levels (1%..99%). MINN = minimum players in a cell before we trust its own spread.
QL = np.arange(1, 100) / 100.0
MINN = 150
# residual_table(): for every cell, the 99 percentiles of (actual - predicted). If a cell has too few players (<150) it falls back to the position+tier spread, and if that has <30 it falls back to the whole position.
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
# apply_table(): prediction + the cell's 99 percentile misses = 99 scenarios, floored at 0 points.
def apply_table(tab, mu, pos, t, ib):
    out = np.zeros((len(mu), 99))
    for i in range(len(mu)):
        out[i] = np.clip(mu[i] + tab[(pos.iat[i], t[i], ib[i])], 0, None)
    return out

# Run calibration once per scoring setup. For each: score predicted and actual points, take the residuals, and build the tables.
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
    # Honest coverage check: for each held-out season, build the spread table from the OTHER seasons only, then see how often the real result landed below each percentile. A calibrated model lands below p10 about 10% of the time, and so on. Results go to report.json by cut week.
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
    # Keep the final tables (built from all seasons) for the real predictions.
    CAL[cid] = dict(edges=edges, tab=residual_table(res, pos_tr, t, ib))
    log('calibrated', cid, 'cov W=8', report['configs'][cid]['coverage_by_W'].get('8'))
# pooled overall coverage (std config)
json.dump(report, open(f'{A.out}/report.json', 'w'), indent=1, default=str)

# ---------------- baselines (out-of-season) ----------------
# STEP 8: baseline. Compare the model's error against the naive guess 'same PPG as last time' at several cut weeks. Lower error = better. Saved in report.json.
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
# STEP 9: replica ADP model. The site already had a replica of draft position (ADP) for past years. This trains a model to imitate it from stats alone. It is only a stand-in: it is not validated for players without draft stock, and make_site.py throws its output away for the outlook year (no ADP column is shown).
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
# STEP 10: predict_next(T, w): the real predictions for season T using the prior season through week w.
def predict_next(T, w, out_dir):
    d = build(T, w, fullprior=False)
    # PLAYER FILTER, part 1: his last NFL season must be within the last two seasons of T (or unknown).
    # eligibility: active recently, material production
    last = P.last_season.reindex(d.player_id).values
    d = d[(last >= T - 2) | pd.isna(last)].copy()
    # PLAYER FILTER, part 2: must be on a current roster. Injured reserve, PUP, suspended, etc. COUNT as in the league (injured stars stay); cut, retired, practice squad, or no team do not.
    # roster test: still on a team's CURRENT roster (injured reserve counts as in the league; cut, retired, practice squad, or not on any roster does not)
    rs_ = ROSTER.reindex(d.player_id).values
    d['status'] = rs_
    d = d[pd.Series(rs_, index=d.index).isin(['ACT', 'RES', 'PUP', 'NWT', 'RSR', 'SUS', 'EXE', 'INA', 'TRD'])].copy()
    # PLAYER FILTER, part 3: real production, 40+ PPR points over the last three seasons or 15+ in the latest. An injured player who missed a year still passes; a roster filler with no production does not.
    # production test: real production in the last three seasons (so an injured player who missed 1-2 seasons still counts)
    pts3 = d[['p_pts', 'q_pts']].fillna(0).sum(axis=1) + (d.r_ppg.fillna(0) * d.r_g)
    d = d[(pts3 >= 40) | (d.p_pts.fillna(0) >= 15)].copy()
    d = d.reset_index(drop=True)
    # Predict each stat with its final model (never below 0), then the replica ADP stand-in (the site does not display it for the outlook year).
    d['name'] = d.player_id.map(name_map)
    C = pd.DataFrame({c: np.clip(MODELS[c].predict(d[FEATS]), 0, None) for c in MODEL_COMPS})
    ly = ADPM.predict(d[FEATS]); d['adp'] = np.exp(ly)
    d['rank'] = d.adp.rank(method='first').astype(int)
    # For each scoring setup: score the predicted stats into a mean, drop each player into his calibration cell, and output his 99 scenarios (rounded to 0.1 points) plus name, position, age.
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

# MAIN: run both predictions and save them in the out folder.
#  1) next season (CUR+1, e.g. 2027) from the current partial season -> next_bundle_raw.json
#  2) the current-season board with the same filter (who is eligible) -> board_cur_bundle_raw.json
# make_site.py then converts these into the files the web page reads.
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
