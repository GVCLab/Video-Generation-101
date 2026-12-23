"""Replay the CPU example and export intermediate states for the handbook."""
from pathlib import Path
import json
import tempfile
import os
import platform
import torch

root = Path(__file__).resolve().parents[1]
example = (root / 'docs/hands-on-lab.md').read_text().split('## 5. 实验三')[1]
code = example.split('```python\n')[1].split('```')[0]
update = 'result += model(torch.cat((result, s), dim=1)) / 32'
assert code.count(update) == 1
states = []
with tempfile.TemporaryDirectory() as work:
    cwd = os.getcwd()
    try:
        os.chdir(work)
        exec(code.replace(update, 'states.append(result.clone())\n        ' + update))
        states.append(result)
    finally:
        os.chdir(cwd)
tracks = torch.stack(states).reshape(33, 24, 8, 2)
for step in (0, 16, 32):
    x = (tracks[step, :, :, 0] * 10000).round().int()
    dx = x.diff(dim=1)
    print(step, "net right, strictly right, strictly left:",
          int((x[:, -1] > x[:, 0]).sum()), int((dx > 0).all(1).sum()),
          int((dx < 0).all(1).sum()))
data = dict(torch=str(torch.__version__), python=platform.python_version(),
            tracks=(tracks*10000).round().int().tolist(), scale=10000)
(root / 'assets/handbook/tracks.js').write_text('const flowDemo = ' + json.dumps(data,separators=(',',':')) + ';\n')
