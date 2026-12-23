"""Read-only public listing audit. No model/media files are fetched.
Run from the repository root. Redirect stdout to a new snapshot for comparison.
"""
import concurrent.futures as cf
import datetime
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

models = """zai-org/CogVideoX-2b zai-org/CogVideoX1.5-5B Wan-AI/Wan2.2-TI2V-5B
Wan-AI/Wan2.2-T2V-A14B tencent/HunyuanVideo-1.5 Lightricks/LTX-2.5
Lightricks/LTX-2.3 tencent/Hy-Nomas GensPI/Vidu-S3 MiniMaxAI/MiniMax-H3
genmo/mochi-1-preview OpenMOSS-Team/MOVA-360p""".split()
datasets = sorted(set(re.findall(r'https://huggingface.co/datasets/([\w.-]+/[\w.-]+)',
                                Path('resources/datasets.md').read_text())))
repos = """zai-org/CogVideo Wan-Video/Wan2.2 Tencent-Hunyuan/HunyuanVideo-1.5
Lightricks/LTX-2 NJU-PCALab/OpenVid-1M NVlabs/Sana OpenMOSS/MOVA
hao-ai-lab/FastVideo genmoai/mochi""".split()

def request(pair):
    kind,name = pair
    prefix = 'https://api.github.com/repos/' if kind=='code' else f'https://huggingface.co/api/{kind}/'
    row = dict(kind=kind,requested=name,api=prefix+name)
    try:
        with urlopen(Request(row['api'],headers={'User-Agent':'VG101-catalog'}),timeout=30) as r:
            data = json.load(r)
            row.update(status=r.status, resolved=r.url)
        if kind=='code':
            row.update(id=data['full_name'], archived=data['archived'],branch=data['default_branch'])
        else:
            files = [x['rfilename'] for x in data['siblings']]
            row.update(id=data['id'],revision=data['sha'],gated=data.get('gated'),
                       files=len(files), extensions=dict(sorted({
                         ext:sum(x.lower().endswith('.'+ext) for x in files)
                         for ext in ('safetensors','pt','bin','pth','zip','tar','parquet','mp4','csv','json','jsonl')
                         if any(x.lower().endswith('.'+ext) for x in files)}.items())))
    except Exception as exc:
        row.update(status=getattr(exc,'code',None),error=str(exc))
    return row

def audit(pair):
    for attempt in range(3):
        row=request(pair)
        if row['status'] is not None and row['status']<500:
            break
        time.sleep(1+attempt)
    return row

if __name__=='__main__':
    jobs = [(k,n) for k,items in [('models',models),('datasets',datasets),('code',repos)] for n in items]
    with cf.ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(audit,jobs))
    json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),items=rows),
              sys.stdout,indent=2,ensure_ascii=False)
