from model import *
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
if __name__=='__main__':
 d=load(); e=evaluate(d); e.to_csv(ROOT/'outputs/backtest.csv',index=False); m=metrics(e); m.to_csv(ROOT/'outputs/metrics.csv',index=False); print(m.to_string(index=False)); print('days',len(d),'missing',d.Care.isna().sum())
 for t in TARGETS:
  best=m[m.Target==t].sort_values('MAE').iloc[0].Model; f=forecast(d,e,t,best,30); f.to_csv(ROOT/f'outputs/{t}_forecast.csv'); ax=d[t].tail(120).plot(figsize=(9,4),label='Observed'); ax.plot(f.index,f.Forecast,label=best); ax.fill_between(f.index,f.Lower.to_numpy(),f.Upper.to_numpy(),alpha=.2); ax.legend(); ax.set_title(t+' | 30-day forecast'); ax.figure.tight_layout(); ax.figure.savefig(ROOT/f'outputs/{t}.png',dpi=150); plt.close()
 d[TARGETS].plot(subplots=True,figsize=(9,7)); plt.tight_layout(); plt.savefig(ROOT/'outputs/history.png',dpi=150); plt.close()
 STL(d.Care.ffill(),period=7,robust=True).fit().plot(); plt.tight_layout(); plt.savefig(ROOT/'outputs/decomposition.png',dpi=150); plt.close()
