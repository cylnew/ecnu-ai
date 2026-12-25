"""Download only the official splits. Keep a valid existing copy offline."""
import json
from pathlib import Path
import requests

root = Path("data")
root.mkdir(exist_ok=True)
for name, count in [('train',29000),('val',1014),('test',1000)]:
    path = root / (name + '.jsonl')
    if not path.exists():
        r = requests.get('https://huggingface.co/datasets/bentrevett/multi30k/resolve/main/'+path.name,timeout=120)
        r.raise_for_status()
        content = r.content
    else:
        content = path.read_bytes()
    rows = [json.loads(line) for line in content.splitlines()]
    if len(rows) != count or not all({'de','en'} <= row.keys() for row in rows):
        raise ValueError(f'Unexpected split: {name}')
    if not path.exists():
        path.write_bytes(content)
    print(name,count)
