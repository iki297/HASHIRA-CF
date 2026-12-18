# Build the JMA station dataset in the pipeline format: measured temperature, RH and
# station pressure from JMA, with UV index and particulate matter from the Open-Meteo
# archive (the same columns as ../../data/kanazawa_outdoor_training.csv).
# JMA labels hour h as the hour ending at h; the timestamp is date + h hours.
import pandas as pd, numpy as np
j=pd.read_csv('../../data/jma/jma_kanazawa_hourly.csv')
for c in ['p_stn','temp','rh']: j[c]=pd.to_numeric(j[c].astype(str).str.replace(r'[\)\]\s]','',regex=True),errors='coerce')
j['timestamp']=pd.to_datetime(j.date)+pd.to_timedelta(j.hour.astype(int),unit='h')
o=pd.read_csv('../../data/kanazawa_outdoor_training.csv',parse_dates=['timestamp'])
m=o[['timestamp','PM2_5','PM10','UV']].merge(j[['timestamp','temp','rh','p_stn']],on='timestamp',how='inner')
m=m.rename(columns={'temp':'Temperature','rh':'Humidity','p_stn':'BarPressure'})[['timestamp','Temperature','Humidity','BarPressure','PM2_5','PM10','UV']]
m.to_csv('../../data/jma/jma_kanazawa_training.csv',index=False)
print(len(o),len(m), m.isna().mean().round(4).to_dict())
print('RH correlation with ERA5', np.corrcoef(*o.merge(m,on='timestamp')[['Humidity_x','Humidity_y']].dropna().values.T)[0,1].round(3))
