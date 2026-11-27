import os
import requests
import subprocess
from urllib.parse import quote

proj = r'C:\Users\адмін\.gemini\antigravity\scratch\fire_detection_kp\CAIR-Dataset'
os.makedirs(proj, exist_ok=True)
for name in ['Fire images.rar', 'Normal Images 1.rar']:
    url = f'https://raw.githubusercontent.com/cair/Fire-Detection-Image-Dataset/master/{quote(name)}'
    out = os.path.join(proj, name)
    if not os.path.exists(out):
        r = requests.get(url)
        with open(out, 'wb') as f:
            f.write(r.content)
    subprocess.run(['tar', '-xf', out, '-C', proj], check=False)

for d, dn, fn in os.walk(proj):
    print(d, len(dn), 'dirs,', len(fn), 'files')
