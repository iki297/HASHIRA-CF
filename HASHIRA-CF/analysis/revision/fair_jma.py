# HASHIRA-CF and the machine-learning/causal baselines on the JMA station data
# (Table 5): runs ../fair.py with the JMA dataset and the outdoor temperature bound.
# Output: fair_jma.csv, s_jma.txt (MASE scale)
import os, sys
sys.path.insert(0,'..'); os.chdir(os.path.dirname(os.path.abspath(__file__)))
src=open('../fair.py').read()
src=src.replace("../data/kanazawa_outdoor_training.csv","../../data/jma/jma_kanazawa_training.csv")
src=src.replace("for mod,tag in [('crfmod','orig0C'),('crfmod_neg','neg40C')]:","for mod,tag in [('crfmod_neg','jma')]:")
exec(compile(src,'fair.py','exec'))
