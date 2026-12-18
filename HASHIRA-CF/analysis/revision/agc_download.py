# Download only the time-series part of the 3rd Autonomous Greenhouse Challenge
# dataset (4TU.ResearchData, doi:10.4121/21960932, CC BY 4.0) without the image archive.
# Output: ../../data/agc/e1/..., ../../data/agc/e2/...   (pip install remotezip)
import os
from remotezip import RemoteZip
OUT='../../data/agc'
for tag,u in [('e1','https://data.4tu.nl/file/95b19407-d3ef-404c-a613-083dd13a383f/46dbe7ad-6278-4658-89eb-7bc93899010f'),
              ('e2','https://data.4tu.nl/file/95b19407-d3ef-404c-a613-083dd13a383f/de758082-e825-4c13-b20e-5f84b4e2d1de')]:
    with RemoteZip(u) as z:
        L=[i for i in z.infolist() if 'TimeSeries' in i.filename and not i.filename.endswith('/') and '~$' not in i.filename and 'DS_Store' not in i.filename]
        for i in L: z.extract(i, os.path.join(OUT,tag)); print(tag,i.file_size,i.filename)
