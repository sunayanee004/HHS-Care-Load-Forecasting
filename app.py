import streamlit as st
from model import *
import plotly.graph_objects as go
st.set_page_config(page_title='HHS Care Forecasting',layout='wide')
st.title('Predictive Forecasting of Care Load & Placement Demand')
st.caption('Historical-data research prototype | Not an official HHS forecast')
@st.cache_data
def data(): return load(),pd.read_csv(ROOT/'outputs/backtest.csv')
d,e=data(); m=metrics(e)
h=st.sidebar.slider('Forecast horizon (days)',7,30,14); model=st.sidebar.selectbox('Model',['Best by backtest MAE']+MODELS); capacity=st.sidebar.number_input('Illustrative capacity threshold',min_value=1,value=3000); shock=st.sidebar.slider('Additional daily net intake scenario',-100,100,0)
st.write('Forecast origin:',str(d.index[-1].date())); st.warning('Forecasts start after the last dataset date, not today. Capacity threshold is user-defined; intervals are empirical and not guaranteed.')
fs={}
for t in TARGETS:
 chosen=m[m.Target==t].sort_values('MAE').iloc[0].Model if model== 'Best by backtest MAE' else model
 f=forecast(d,e,t,chosen,h); fs[t]=f
 st.subheader(t+' forecast | '+chosen); fig=go.Figure(); hist=d[t].tail(90); fig.add_scatter(x=hist.index,y=hist,name='Observed'); fig.add_scatter(x=f.index,y=f.Lower,name='Lower',line=dict(width=0)); fig.add_scatter(x=f.index,y=f.Upper,fill='tonexty',name='Empirical 90% band',line=dict(width=0)); fig.add_scatter(x=f.index,y=f.Forecast,name='Forecast'); st.plotly_chart(fig,use_container_width=True)
 st.dataframe(f.round(1)); st.download_button('Download '+t,f.to_csv(),t+'.csv')
st.subheader('Capacity and flow scenario'); f=fs['Care']; scenario=(f.Forecast+shock*np.arange(1,h+1)).clip(lower=0); pressure=fs['Transfers'].Forecast-fs['Discharges'].Forecast
st.line_chart(pd.DataFrame({'Baseline care':f.Forecast,'Scenario care':scenario,'Threshold':capacity})); st.line_chart(pressure.rename('Net transfer pressure'))
ex=scenario[scenario>=capacity]; st.metric('First projected threshold crossing',str((ex.index[0]-d.index[-1]).days)+' days' if len(ex) else 'None in horizon'); st.caption('Scenario is a sensitivity calculation, not a causal forecast. Breach probability is not calibrated.')
st.subheader('Model comparison'); st.dataframe(m.round(2)); st.subheader('Horizon error'); e['Window']=pd.cut(e.Horizon,[0,7,14,30]); st.dataframe(e.groupby(['Target','Model','Window'],observed=True).Error.apply(lambda x:x.abs().mean()).rename('MAE').reset_index()); st.subheader('Historical data'); st.line_chart(d[TARGETS]); st.image(str(ROOT/'outputs/decomposition.png'))
