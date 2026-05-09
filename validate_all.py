"""全面验证: 跨日稳定性 + IC + 分布对比"""
import sys, os, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from scipy import stats

t0 = time.time()

def norm(s): return str(s).split('.')[0].zfill(6)
def load_comm(date_str):
    df = pd.read_csv(f'data_cache/ml_data/factors/2026/factors_{date_str.replace("-","")}.csv')
    df['symbol'] = df['instrument'].str.replace('.XSHE', '.SZ').str.replace('.XSHG', '.SH')
    df['code'] = df['symbol'].apply(norm)
    return df

date1, date2 = "2026-04-28", "2026-04-29"
comm1 = load_comm(date1); comm2 = load_comm(date2)
own1 = pd.read_parquet(f'data_cache/factors/2026/{date1}/factors.parquet')
own2 = pd.read_parquet(f'data_cache/factors/2026/{date2}/factors.parquet')
for d in [own1, own2]: d['code'] = d['symbol'].apply(norm)
print(f"数据加载 [{time.time()-t0:.0f}s]")

# 计算 0428 的财务因子
print(f"计算 {date1} 财务...")
fin1_data = {}
for table in ['income','balance']:
    p = f'data_cache/market_data/quarterly/financial_{table}'
    try:
        dirs = sorted([d for d in os.listdir(p) if os.path.isdir(f'{p}/{d}')])
    except (FileNotFoundError, NotADirectoryError):
        print(f"  跳过 {table}: 目录不存在 {p}")
        continue
    parts = []
    for d in dirs[-8:]:
        for f in glob.glob(f'{p}/{d}/*.parquet'):
            parts.append(pd.read_parquet(f))
    df = pd.concat(parts)
    if 'report_date' in df.columns:
        df['report_date'] = pd.to_datetime(df['report_date'])
    df['code'] = df['symbol'].apply(norm)
    fin1_data[table] = df

inc = fin1_data.get('income')
bal = fin1_data.get('balance')
if inc is None or bal is None:
    print(f"  缺少财务数据 (income={inc is not None}, balance={bal is not None})")
else:
    codes = sorted(set(own1['code']))

    for col in ['net_profit','operating_revenue','total_revenue','operating_profit',
                'total_profit','operating_cost','sale_expense','admin_expense',
                'financial_expense']:
        if col in inc.columns:
            vals = {}
            for c in codes:
                sdf = inc[inc['code']==c].sort_values('report_date')
                vals[c] = float(sdf[col].tail(4).sum()) if len(sdf)>=4 else np.nan
            own1[f'{col}_ttm'] = own1['code'].map(vals)

    for col in ['total_assets','total_liabilities','total_equity','total_shares']:
        if col in bal.columns:
            vals = {}
            for c in codes:
                sdf = bal[bal['code']==c].sort_values('report_date')
                vals[c] = float(sdf[col].iloc[-1]) if len(sdf)>0 else np.nan
            own1[col] = own1['code'].map(vals)

    for num, den, name in [
        ('net_profit_ttm','total_equity','roe_ttm'),
        ('net_profit_ttm','total_assets','roa_ttm'),
        ('total_liabilities','total_assets','debt_to_asset_ratio'),
        ('total_liabilities','total_equity','debt_to_equity_ratio')]:
        if num in own1.columns and den in own1.columns:
            own1[name] = np.where(own1[den]!=0, own1[num]/own1[den], np.nan)
    if 'net_profit_ttm' in own1.columns:
        own1['ebit'] = own1['net_profit_ttm']

    print(f"  财务因子 ready [{time.time()-t0:.0f}s]")

# 去重
o1 = own1.drop_duplicates('code').set_index('code')
o2 = own2.drop_duplicates('code').set_index('code')
c1 = comm1.drop_duplicates('code').set_index('code')
c2 = comm2.drop_duplicates('code').set_index('code')

common = sorted(set(o1.index) & set(o2.index) & set(c1.index) & set(c2.index))
print(f"四集公共: {len(common)} [{time.time()-t0:.0f}s]")

cc = [c for c in comm1.columns if c not in ('instrument','trade_date','symbol','code')]
ol = {c.lower():c for c in own1.columns if c not in ('date','symbol','code')}
cl = {c.lower():c for c in cc}

# ===== 1. 跨日稳定性 =====
print(f"\n{'='*60}")
print(f" 1. 跨日稳定性 (需 Day1+Day2 都有数据的因子)")
print(f"{'='*60}")

stable = []
for k in sorted(set(cl)&set(ol)):
    cc1_, co1 = cl[k], ol[k]
    if cc1_ not in c1.columns or cc1_ not in c2.columns: continue
    if co1 not in o1.columns or co1 not in o2.columns: continue
    a = c1.loc[common].get(cc1_); b = o1.loc[common].get(co1)
    x = c2.loc[common].get(cc1_); y = o2.loc[common].get(co1)
    if a is None or b is None or x is None or y is None: continue
    a=np.array(a,dtype=float); b=np.array(b,dtype=float)
    x=np.array(x,dtype=float); y=np.array(y,dtype=float)
    m = ~np.isnan(a) & ~np.isnan(b) & ~np.isnan(x) & ~np.isnan(y)
    if m.sum() < 5: continue
    r1=np.corrcoef(a[m],b[m])[0,1]; r2=np.corrcoef(x[m],y[m])[0,1]
    rd=np.corrcoef(x[m]-a[m],y[m]-b[m])[0,1]
    stable.append((k, r1, r2, rd, m.sum()))

stable.sort(key=lambda x: -x[1])
n_s = sum(1 for s in stable if s[1]>0.90 and s[2]>0.90)
print(f"两天都 ρ>0.90: {n_s}/{len(stable)}")
print(f"\n{'因子':<28s} {'D1 ρ':>7s} {'D2 ρ':>7s} {'Δρ':>7s}")
print(f"{'─'*55}")
for n,r1,r2,rd,cnt in stable[:25]:
    print(f"{n:<28s} {r1:7.4f} {r2:7.4f} {rd:7.4f} {'✅' if r1>.9 and r2>.9 else '⚠️'}")
if len(stable)>25:
    print(f" ... +{len(stable)-25}")

# ===== 2. IC 验证 =====
print(f"\n{'='*60}")
print(f" 2. IC 验证 (因子 → future_return_1d 秩相关)")
print(f"{'='*60}")

fr = c2.loc[common, 'future_return_1d'].values.astype(float)
ic_r = []
for k in sorted(set(cl)&set(ol)):
    cc2, co2 = cl[k], ol[k]
    if cc2 not in c2.columns or co2 not in o2.columns: continue
    a = np.array(c2.loc[common, cc2], dtype=float)
    b = np.array(o2.loc[common, co2], dtype=float)
    ma = ~np.isnan(a)&~np.isnan(fr); mb = ~np.isnan(b)&~np.isnan(fr)
    icc = stats.spearmanr(a[ma], fr[ma])[0] if ma.sum()>=10 else np.nan
    ico = stats.spearmanr(b[mb], fr[mb])[0] if mb.sum()>=10 else np.nan
    if not np.isnan(icc) and not np.isnan(ico):
        ic_r.append((k, icc, ico, abs(icc-ico), np.sign(icc)==np.sign(ico)))

ic_r.sort(key=lambda x: -x[3])
if not ic_r:
    print("IC验证: 无有效数据")
else:
    n_sign = sum(1 for r in ic_r if r[4])
    print(f"IC方向一致: {n_sign}/{len(ic_r)} = {n_sign/len(ic_r)*100:.0f}%")
print(f"\n{'因子':<28s} {'商业IC':>7s} {'我的IC':>7s} {'|Δ|':>7s} {'同向'}")
print(f"{'─'*55}")
for n,icc,ico,d,s in ic_r[:20]:
    print(f"{n:<28s} {icc:7.4f} {ico:7.4f} {d:7.4f} {'✅' if s else '❌'}")

# ===== 3. 分布对比 =====
print(f"\n{'='*60}")
print(f" 3. 分布对比 (ρ>0.95, pairs>50)")
print(f"{'='*60}")

gm = []
for k in sorted(set(cl)&set(ol)):
    cc2, co2 = cl[k], ol[k]
    if cc2 not in c2.columns or co2 not in o2.columns: continue
    a=np.array(c2.loc[common,cc2],dtype=float); b=np.array(o2.loc[common,co2],dtype=float)
    m=~np.isnan(a)&~np.isnan(b)
    if m.sum()<50: continue
    r=np.corrcoef(a[m],b[m])[0,1]
    if r>0.95: gm.append((k,r,m.sum(),a[m],b[m]))
gm.sort(key=lambda x:-x[1])

print(f"ρ>0.95 & pairs>50: {len(gm)}")
for nm,r,n,cv,ov in gm[:10]:
    qs=[10,25,50,75,90]
    print(f"\n{nm} (ρ={r:.4f} n={n})")
    print(f"  {'P':>4s} {'商业':>12s} {'我':>12s} {'Δ':>10s}")
    for q in qs:
        cq=np.percentile(cv,q); oq=np.percentile(ov,q)
        print(f"  P{q:<3d} {cq:12.4f} {oq:12.4f} {cq-oq:10.4f}")

print(f"\n总耗时: {time.time()-t0:.0f}s")
