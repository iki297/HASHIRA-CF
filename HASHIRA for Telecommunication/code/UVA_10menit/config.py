# Dataset UVA, resolusi 10 menit. 8 link outdoor: (sensor, gateway) -> node 1..8
LINKS=[('sensor02','gatewayA'),('sensor02','gatewayC'),('sensor04','gatewayA'),('sensor04','gatewayC'),
       ('sensor05','gatewayA'),('sensor05','gatewayC'),('sensor08','gatewayA'),('sensor08','gatewayB')]
STEP='10min'; LAGS=[1,2,3,6,36,144]; MA=[6,144]; WIN=36; GAP_LIMIT=18; HYST=2
DATA='data_10min.csv'
EW_NODES=[1,2,3,4,5,6,7,8]   # early warning & simulasi: semua link

# Lokasi data asli (folder dataset/ di repo); bisa diganti dengan variabel lingkungan DATA_RAW
import os as _os
RAW_DIR = _os.environ.get('DATA_RAW', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'dataset', 'uva_lorawan'))
