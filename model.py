from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
ROOT=Path(__file__).resolve().parent
MODELS=['Naive','Moving average','ARIMA','SARIMA','Exponential smoothing','Random forest','Gradient boosting']
TARGETS=['Care','Discharges','Transfers']
def load():
    d=pd.read_csv(ROOT/'data.csv').dropna(how='all'); d.columns=['Date','Intake','CBP','Transfers','Care','Discharges']; d.Date=pd.to_datetime(d.Date)
    for c in d.columns[1:]: d[c]=pd.to_numeric(d[c].astype(str).str.replace(',',''),errors='coerce')
    return d.set_index('Date').sort_index().asfreq('D')
def features(s, date):
    a=np.asarray(s); return [a[-1],a[-7],a[-14],a[-7:].mean(),a[-14:].mean(),a[-7:].var(),a[-14:].var(),date.dayofweek,date.month]
def predict(s,model,h):
    s=s.ffill().dropna(); idx=pd.date_range(s.index[-1]+pd.Timedelta(days=1),periods=h); a=s.values
    if model=='Naive': p=np.repeat(a[-1],h)
    elif model=='Moving average': p=np.repeat(a[-7:].mean(),h)
    elif model in ['ARIMA','SARIMA']:
        p=SARIMAX(s,order=(1,1,0),seasonal_order=(1,0,0,7) if model=='SARIMA' else (0,0,0,0),enforce_stationarity=False).fit(disp=False,maxiter=40).forecast(h)
    elif model=='Exponential smoothing': p=ExponentialSmoothing(s,trend='add',damped_trend=True,seasonal='add',seasonal_periods=7).fit().forecast(h)
    else:
        X=[features(a[:i],s.index[i]) for i in range(14,len(a))]; y=a[14:]; m=RandomForestRegressor(n_estimators=60,min_samples_leaf=3,random_state=42,n_jobs=1) if model=='Random forest' else GradientBoostingRegressor(random_state=42,max_depth=2); m.fit(X,y); hist=list(a); p=[]
        for date in idx:
            v=max(0,float(m.predict([features(hist,date)])[0])); p.append(v); hist.append(v)
    return pd.Series(np.maximum(0,np.asarray(p)),index=idx)
def evaluate(d):
    rows=[]
    for target in TARGETS:
        for model in MODELS:
            for offset in [90,60,30]:
                train=d[target].iloc[:-offset]; actual=d[target].iloc[-offset:len(d)-offset+30]; pred=predict(train,model,30)
                for i,(date,y) in enumerate(actual.items()):
                    if pd.notna(y): rows.append([target,model,offset,i+1,date,y,pred.loc[date],y-pred.loc[date]])
    return pd.DataFrame(rows,columns=['Target','Model','OriginOffset','Horizon','Date','Actual','Prediction','Error'])
def metrics(e):
    rows=[]
    for (t,m),g in e.groupby(['Target','Model']):
        nz=g.Actual!=0; rows.append([t,m,len(g),g.Error.abs().mean(),np.sqrt((g.Error**2).mean()),(g.loc[nz,'Error'].abs()/g.loc[nz,'Actual'].abs()).mean()*100])
    return pd.DataFrame(rows,columns=['Target','Model','N','MAE','RMSE','MAPE'])
def forecast(d,e,target,model,h):
    p=predict(d[target],model,h); g=e[(e.Target==target)&(e.Model==model)]; q=g.Error.quantile([.05,.95]); return pd.DataFrame({'Forecast':p,'Lower':(p+q.iloc[0]).clip(lower=0),'Upper':(p+q.iloc[1]).clip(lower=0)})
