#!/usr/bin/env python3
"""增强版遗传算法因子挖掘 — 含多操作符、long-short 回测"""
from __future__ import annotations

import argparse, logging, random, re, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.ic_core import cross_sectional_ic

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)
ML_DIR = CACHE_DIR / "ml_data" / "factors_weekly"

# ── 操作符 ──
WINDOWS = [3, 5, 10, 20, 30, 60, 120, 240]
UNARY = ["log", "sqrt", "abs", "rank", "zscore", "sign", "neg", "inv"]
ROLLING = ["sma", "ema", "std", "rsi", "macd", "momentum", "roc", "skew", "kurt", "min", "max", "delta"]
BINARY = ["+", "-", "*", "/"]

def _lr(x): return np.log(x.abs().clip(lower=1e-12))
def _sr(x): return np.sqrt(x.clip(lower=0))
def _rk(x): return x.rank(pct=True) if x.notna().sum()>=2 else pd.Series(np.nan, index=x.index)
def _zs(x): v=x.notna().sum(); return (x-x.mean())/(x.std()+1e-12) if v>=2 else pd.Series(np.nan, index=x.index)
def _sg(x): return np.sign(x)
def _ng(x): return -x
def _iv(x): return 1.0/x.clip(lower=1e-12)
def _sma(x,w): return x.rolling(w, min_periods=max(1,w//2)).mean()
def _ema(x,w): return x.ewm(span=w, min_periods=max(1,w//2), ignore_na=True).mean()
def _std(x,w): return x.rolling(w, min_periods=max(1,w//2)).std()
def _rsi(x,w):
    d=x.diff(); g=d.clip(lower=0).rolling(w, min_periods=max(1,w//2)).mean(); l=(-d.clip(upper=0)).rolling(w, min_periods=max(1,w//2)).mean()
    return 100-100/(1+g/(l+1e-12))
def _macd(x,w): return x.ewm(span=w//2, min_periods=1).mean()-x.ewm(span=w, min_periods=1).mean()
def _mom(x,w): return x-x.shift(w)
def _roc(x,w): return x.pct_change(w, fill_method=None)
def _skw(x,w): return x.rolling(w, min_periods=max(1,w//2)).skew()
def _kur(x,w): return x.rolling(w, min_periods=max(1,w//2)).kurt()
def _min(x,w): return x.rolling(w, min_periods=max(1,w//2)).min()
def _max(x,w): return x.rolling(w, min_periods=max(1,w//2)).max()
def _del(x,w): return x.diff(w)
def _bol(x,w): m=_sma(x,w); s=_std(x,w); return (x-(m-2*s))/((m+2*s)-(m-2*s)+1e-12)
SAFE = {"log":_lr,"sqrt":_sr,"abs":np.abs,"rank":_rk,"zscore":_zs,"sign":_sg,"neg":_ng,"inv":_iv,
        "sma":_sma,"ema":_ema,"std":_std,"rsi":_rsi,"macd":_macd,"momentum":_mom,"roc":_roc,
        "skew":_skw,"kurt":_kur,"min":_min,"max":_max,"delta":_del,"boll_pos":_bol}

def cnt_nodes(e): return len(re.findall(r"[a-zA-Z_]\w*|[-+*/()]|\d+\.?\d*", e))
def expr_dep(e): m=c=0; [exec(('c+=1;m=max(m,c)') if ch=='(' else ('c-=1' if ch==')' else '')) for ch in e]; return m

# ── 数据 ──
def load_data(s, e):
    dfs=[]; files=sorted(ML_DIR.glob("factors_*.csv"))
    for f in files:
        try:
            df=pd.read_csv(f, low_memory=False); df["date"]=pd.to_datetime(df["date"])
            df=df[(df["date"]>=s)&(df["date"]<=e)]
            if len(df)>0: dfs.append(df)
        except: pass
    pan=pd.concat(dfs, ignore_index=True).rename(columns={"stock_id":"instrument"})
    pan=pan.sort_values(["date","instrument"]).reset_index(drop=True)
    return pan

def build_panel(pan):
    excl={"instrument","stock_name","date","pchg"}
    cols=[c for c in pan.columns if c not in excl]
    cov=pan[cols].notna().mean(); valid=cov[cov>=0.5].index.tolist()
    keep=["date","instrument","pchg","close"]
    for c in ("open","high","low","close","volume","amount"):
        if c in pan.columns and c not in keep: keep.append(c)
    for c in valid:
        if c not in keep: keep.append(c)
    keep=[c for c in keep if c in pan.columns]
    df=pan[keep].copy().rename(columns={"pchg":"returns"})
    df=df.set_index(["date","instrument"]).sort_index()
    for col in valid:
        if col in df.columns:
            s_=df[col]; m=s_.median(); d=(s_-m).abs().median(); d=d if d>1e-12 else 1
            df[col]=s_.clip(m-3*d*1.4826, m+3*d*1.4826)
            st=s_.std(); df[col]=(df[col]-s_.mean())/(st if st>1e-12 else 1)
    return df

# ── GA ──
class GAMiner:
    def __init__(self, base, data, pop=100, gen=30):
        self.base=list(base); self.data=data; self.pop=pop; self.gen=gen; self.ret=data["returns"]
        self.rp=None
        try: self.rp=self.ret.unstack()
        except: pass
        from deap import base as db, creator as dc, tools
        self._dc=dc; self._db=db; self._tools=tools
        if hasattr(dc,"FitnessMax"): del dc.FitnessMax
        if hasattr(dc,"Individual"): del dc.Individual
        dc.create("FitnessMax", db.Fitness, weights=(1.0,))
        dc.create("Individual", list, fitness=dc.FitnessMax)
        tb=db.Toolbox()
        tb.register("individual", self._rand); tb.register("population", tools.initRepeat, list, tb.individual)
        tb.register("mate", self._xm); tb.register("mutate", self._mut)
        tb.register("select", tools.selTournament, tournsize=3); tb.register("evaluate", self._eval)
        self.tb=tb

    def _rand(self):
        v=self.base; t=random.choices(["single","unary","rolling","binary"],[0.15,0.35,0.35,0.15])[0]; w=random.choice(WINDOWS)
        if t=="single": return self._dc.Individual([random.choice(v)])
        if t=="unary": return self._dc.Individual([f"{random.choice(UNARY)}({random.choice(v)})"])
        if t=="rolling":
            op=random.choice(ROLLING)
            return self._dc.Individual([f"{op}({random.choice(v)},{w})"])
        return self._dc.Individual([f"({random.choice(v)} {random.choice(BINARY)} {random.choice(v)})"])

    def _comp(self, expr, data=None):
        d=data or self.data; sd={"np":np,"pd":pd}
        for c in d.columns: sd[c]=d[c]
        sd.update(SAFE)
        try:
            r=eval(expr,{"__builtins__":{}},sd)
            return r.replace([np.inf,-np.inf],np.nan) if isinstance(r,pd.Series) else (pd.Series(float(r),index=d.index) if isinstance(r,(int,float,np.number)) else None)
        except: return None

    def _eval(self, ind):
        e=ind[0]; fv=self._comp(e)
        if fv is None or fv.notna().sum()<50: return (0.0,)
        try:
            if self.rp is not None:
                if fv.index.duplicated().any(): fv=fv[~fv.index.duplicated(keep="last")]
                fp=fv.unstack(); ic=cross_sectional_ic(fp,self.rp).dropna()
                if len(ic)<10: return (0.0,)
                im=float(ic.mean()); ir=float(ic.mean()/(ic.std()+1e-8)); pr=float((ic>0).mean())
                cn=cnt_nodes(e); dd=expr_dep(e); cp=min(1.0,cn/80)+(0.2*(dd-6) if dd>6 else 0)
                sc=0.35*abs(ir)+0.30*abs(im)+0.20*pr+0.15*(1-cp)
                ind.ic_mean=im; ind.ic_ir=ir; ind.ic_pos=pr; ind.complexity=cn
                return (max(sc,-1e-6),)
            return (0.0,)
        except: return (0.0,)

    def _xm(self, i1, i2):
        if random.random()<0.7:
            for v in self.base:
                if v in i1[0] and v in i2[0]:
                    i1[0]=i1[0].replace(v,i2[0],1); break
        return i1,i2

    def _mut(self, ind):
        if random.random()<0.3:
            e=ind[0]
            for v in self.base:
                if v in e:
                    new_v=random.choice([x for x in self.base if x!=v])
                    ind[0]=e.replace(v,new_v,1); return ind
            ind[0]=self._rand()[0]
        return ind

    def run(self):
        random.seed(42); np.random.seed(42)
        pop=self.tb.population(n=self.pop)
        for ind,fit in zip(pop,map(self.tb.evaluate,pop)): ind.fitness.values=fit
        hof=self._tools.HallOfFame(10)
        st=0; best=0
        for g in range(self.gen):
            off=self.tb.select(pop,len(pop)); off=[self.tb.clone(o) for o in off]
            for c1,c2 in zip(off[::2],off[1::2]):
                if random.random()<0.7: self.tb.mate(c1,c2); del c1.fitness.values; del c2.fitness.values
            for m in off:
                if random.random()<0.4: self.tb.mutate(m); del m.fitness.values
            inv=[o for o in off if not o.fitness.values]
            for ind,fit in zip(inv,map(self.tb.evaluate,inv)): ind.fitness.values=fit
            pop=self._tools.selBest(pop+off,self.pop)
            hof.update(pop)
            fits=[ind.fitness.values[0] for ind in pop]
            mx=float(np.max(fits)); av=float(np.mean(fits))
            logger.info("  Gen %d: max=%.4f avg=%.4f", g, mx, av)
            if mx>best+1e-6: best=mx; st=0
            else: st+=1
            if st>=8: logger.info("  Early stop gen %d", g); break
        return [{"rank":i+1,"expression":ind[0],"fitness":float(ind.fitness.values[0]),
                 "ic_mean":float(getattr(ind,"ic_mean",0)),"ic_ir":float(getattr(ind,"ic_ir",0)),
                 "ic_pos":float(getattr(ind,"ic_pos",0)),"complexity":int(getattr(ind,"complexity",0))}
                for i,ind in enumerate(hof)]

# ── Backtest ──
def backtest_factor(expr, full_panel, train_split_date="2024-01-01", expr_cache={}):
    """Run long-short backtest with train/test split"""
    if expr not in expr_cache:
        d=full_panel.drop(columns=["returns"],errors="ignore")
        sd={"np":np,"pd":pd}
        for c in d.columns: sd[c]=d[c]
        sd.update(SAFE)
        try:
            fv=eval(expr,{"__builtins__":{}},sd)
            if isinstance(fv,pd.Series): fv=fv.replace([np.inf,-np.inf],np.nan)
            else: return None
        except Exception as ex:
            logger.warning("  Comp failed: %s", ex)
            return None
        expr_cache[expr]=fv
    fv=expr_cache[expr]
    if fv.notna().sum()<100: return None

    # Split by date
    all_dates=sorted(full_panel.index.get_level_values("date").unique())
    train_mask=fv.index.get_level_values("date")<train_split_date
    test_mask=~train_mask

    fv_train=fv[train_mask]; fv_test=fv[test_mask]
    ret=full_panel["returns"]
    ret_train=ret[train_mask]; ret_test=ret[test_mask]

    if len(fv_test)<10 or len(fv_train)<20: return None

    def _ls_bt(fv_part, ret_part):
        try:
            if fv_part.index.duplicated().any(): fv_part=fv_part[~fv_part.index.duplicated(keep="last")]
            if ret_part.index.duplicated().any(): ret_part=ret_part[~ret_part.index.duplicated(keep="last")]
            fw=fv_part.unstack(); rw=ret_part.unstack()
            cs=fw.columns.intersection(rw.columns)
            fw=fw[cs]; rw=rw[cs]; fw=fw.dropna(how="all"); rw=rw.loc[fw.index]
            ranks=fw.rank(axis=1,pct=True)
            long=(ranks>0.7).astype(float); short=(ranks<0.3).astype(float)
            lw=long.div(long.sum(axis=1).clip(lower=1),axis=0)
            sw=short.div(short.sum(axis=1).clip(lower=1),axis=0)
            lr=(lw*rw).sum(axis=1); sr=(sw*rw).sum(axis=1)
            return (lr-sr)/2
        except: return None

    # IC in-sample
    ic_tr=0; ir_tr=0
    try:
        if fv_train.index.duplicated().any(): fv_train_uniq=fv_train[~fv_train.index.duplicated(keep="last")]
        else: fv_train_uniq=fv_train
        fw_tr=fv_train_uniq.unstack()
        if ret_train.index.duplicated().any(): ret_train_uniq=ret_train[~ret_train.index.duplicated(keep="last")]
        else: ret_train_uniq=ret_train
        rw_tr=ret_train_uniq.unstack()
        cs=fw_tr.columns.intersection(rw_tr.columns)
        ic_s=cross_sectional_ic(fw_tr[cs],rw_tr[cs]).dropna()
        if len(ic_s)>5: ic_tr=float(ic_s.mean()); ir_tr=float(ic_s.mean()/(ic_s.std()+1e-8))
    except: pass

    # OOS long-short
    ls=_ls_bt(fv_test, ret_test)
    if ls is None or len(ls.dropna())<5: return None

    ls=ls.dropna()
    total=float(ls.sum()); n=len(ls)
    ann=float((1+total)**(52/n)-1) if n>0 else 0
    sharpe=float(ls.mean()/ls.std()*np.sqrt(52)) if ls.std()>0 else 0
    dd=float((ls.cumsum()-ls.cumsum().cummax()).min())
    win=float((ls>0).mean())

    return {"expression":expr,"ann_return":ann,"sharpe":sharpe,"max_dd":dd,"win_rate":win,
            "trades":n,"ic_in":ic_tr,"ir_in":ir_tr}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train-start",default="2020-01-01"); p.add_argument("--train-end",default="2023-12-31")
    p.add_argument("--test-start",default="2024-01-01"); p.add_argument("--test-end",default="2026-04-30")
    p.add_argument("--pop",type=int,default=80); p.add_argument("--gen",type=int,default=30)
    p.add_argument("--output",default="data_cache/temp/mining_v5")
    a=p.parse_args(); t0=time.time()

    logger.info("Loading data %s ~ %s", a.train_start, a.train_end)
    raw=load_data(a.train_start, a.train_end)
    panel=build_panel(raw); logger.info("Panel shape: %s", panel.shape)

    cols=[c for c in panel.columns if c not in ("returns","close")]
    logger.info("Base factors: %d", len(cols))

    miner=GAMiner(cols,panel,pop=a.pop,gen=a.gen)
    logger.info("GA: pop=%d gen=%d", a.pop, a.gen)
    results=miner.run()
    results.sort(key=lambda x:abs(x["ic_mean"]), reverse=True)

    logger.info("\n=== TOP 10 IN-SAMPLE FACTORS ===")
    for r in results[:10]: logger.info("  %s | IC=%.4f IR=%.4f", r["expression"], r["ic_mean"], r["ic_ir"])

    # Backtest on out-of-sample
    logger.info("\n=== OOS Backtest %s ~ %s ===", a.test_start, a.test_end)
    test_raw=load_data(a.test_start, a.test_end)
    test_panel=build_panel(test_raw)
    logger.info("Test panel: %s", test_panel.shape)

    # Combine train + test for full-panel expression eval
    full_panel = pd.concat([panel, test_panel])
    full_panel = full_panel[~full_panel.index.duplicated(keep="first")]
    logger.info("Full panel: %s (%s ~ %s)", full_panel.shape,
                full_panel.index.get_level_values("date").min().date(),
                full_panel.index.get_level_values("date").max().date())

    cache={}; bt_results=[]
    for r in results[:15]:
        res=backtest_factor(r["expression"], full_panel, train_split_date=a.test_start, expr_cache=cache)
        if res:
            bt_results.append(res)
            logger.info("  %s | Ann=%.2f%% Sharpe=%.2f DD=%.2f%% Win=%.0f%% IC_in=%.4f IR_in=%.4f",
                       res["expression"], res["ann_return"]*100, res["sharpe"], res["max_dd"]*100,
                       res["win_rate"]*100, res["ic_in"], res["ir_in"])

    out=Path(a.output); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out/"mined_factors.csv",index=False)
    if bt_results:
        pd.DataFrame(bt_results).to_csv(out/"backtest_results.csv",index=False)

    print("\n"+"="*70)
    print("TOP 10 IN-SAMPLE MINED FACTORS:")
    print("="*70)
    for r in results[:10]: print(f"  {r['rank']:2d}. {r['expression']}\n       IC={r['ic_mean']:+.4f} IR={r['ic_ir']:+.4f}")
    print("\n"+"="*70)
    print(f"OOS BACKTEST ({a.test_start} ~ {a.test_end}):")
    print("="*70)
    if bt_results:
        bt_results.sort(key=lambda x:x["sharpe"], reverse=True)
        for r in bt_results[:10]:
            print(f"  Ann={r['ann_return']*100:+.2f}% Sharpe={r['sharpe']:.2f} DD={r['max_dd']*100:.1f}% Win={r['win_rate']*100:.0f}%")
            print(f"     {r['expression']}")
    else:
        print("  No backtest results")
    print(f"\nTotal: {time.time()-t0:.1f}s")

if __name__=="__main__": sys.exit(main())
