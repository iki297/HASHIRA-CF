# Resolusi 1 jam (versi paper NetSoft)
STEP='1h'; LAGS=[1,2,3,6,12,24]; MA=[6,24]; WIN=24; GAP_LIMIT=3; HYST=2   # HYST = langkah (2 jam)
DATA='data_1h.csv'

# Lokasi data asli (folder dataset/ di repo); bisa diganti dengan variabel lingkungan DATA_RAW
import os as _os
RAW_DIR = _os.environ.get('DATA_RAW', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'dataset', 'goldoni_vineyard'))
