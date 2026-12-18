# Download hourly observations of the Kanazawa Local Meteorological Office
# (JMA station 47605) from the JMA historical-data pages, one day per request.
# Output: ../../data/jma/jma_kanazawa_hourly.csv   (resumable)
import pandas as pd, numpy as np, time, io, os, subprocess
os.makedirs('../../data/jma',exist_ok=True)
days=pd.date_range('2022-08-04','2026-08-18',freq='D')
out='../../data/jma/jma_kanazawa_hourly.csv'; done=set()
if os.path.exists(out): done=set(pd.read_csv(out).date.unique())
fails=[]
for d in days:
    ds=d.strftime('%Y-%m-%d')
    if ds in done: continue
    url=f"https://www.data.jma.go.jp/stats/etrn/view/hourly_s1.php?prec_no=56&block_no=47605&year={d.year}&month={d.month}&day={d.day}&view="
    for att in range(3):
        try:
            html=subprocess.run(['curl','-sS','-m','30',url],capture_output=True,timeout=40).stdout.decode('utf-8','ignore')
            x=pd.read_html(io.StringIO(html))[0]; break
        except Exception as e:
            x=None; time.sleep(3)
    if x is None or len(x)<24: fails.append(ds); continue
    x.columns=['hour','p_stn','p_sea','prec','temp','dew','vap','rh','ws','wd','sun','rad','snow','snowd','wx','cloud','vis']
    x=x[['hour','p_stn','temp','dew','rh','rad','sun','prec']].copy(); x.insert(0,'date',ds)
    x.to_csv(out,mode='a',header=not os.path.exists(out),index=False)
    time.sleep(0.4)
print('fails',fails)
