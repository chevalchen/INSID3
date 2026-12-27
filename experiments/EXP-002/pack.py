"""Join the first 700 episodes (2 shards) and remaining 1800 (6 shards)."""
import csv
import hashlib
import zipfile
from collections import defaultdict
from pathlib import Path
import sys

n=int(sys.argv[1]) if len(sys.argv)>1 else 2500
dest=Path('joined'+str(n))
dest.mkdir(exist_ok=False)
parts=[('part'+str(j),j,2,0,min(n,700)) for j in range(2)]
if n>700:
    parts.extend(('aux'+str(j),j,6,700,n) for j in range(6))
for folder,j,stride,a,b in parts.copy():
    resume='rest0' if folder=='part0' else 'fix'+folder
    if Path(resume).is_dir():
        parts.append((resume,j,stride,a,b))
sizes={}
for name in ['episodes.csv','candidates.csv']:
    groups=defaultdict(list)
    for folder,j,stride,a,b in parts:
        with (Path(folder)/name).open() as f:
            header=next(f)
            for row in f:
                index=int(row.split(',',1)[0])
                if index>=b:
                    break
                assert index>=a and index%stride==j
                groups[index].append(row)
    with (dest/name).open('x') as f:
        f.write(header)
        for index in range(n):
            rows=groups[index]
            if name=='episodes.csv':
                assert len(rows)==34, (index,len(rows))
                sizes[index]=int(rows[0].split(',')[5])
            else:
                assert sizes[index]==len(rows)
            f.writelines(rows)
    print(name,hashlib.sha256((dest/name).read_bytes()).hexdigest())
with zipfile.ZipFile(str(dest)+'.zip','x',zipfile.ZIP_DEFLATED) as z:
    for name in ['episodes.csv','candidates.csv']:
        z.write(dest/name,name)
