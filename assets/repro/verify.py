"""Check published evidence without model weights. Python standard library only."""
from pathlib import Path
import json


root=Path(__file__).resolve().parent
def data(name):
    return json.loads((root/(name+'.json')).read_text())

def require(condition, message):
    if not condition:
        raise ValueError(message)

for rank in (0,1):
    train=data(f'ddp/train-{rank}')
    resume=data(f'ddp/resume-{rank}')
    require([r['update'] for r in train]==list(range(1,13)), 'missing training update')
    require(train[6:]==resume, f'resume mismatch, rank {rank}')
    negative=data(f'ddp/no-rng-{rank}')
    require(negative[0]['input_sha256']!=train[6]['input_sha256'] and
            negative[0]['parameter_max_abs']>0, 'missing negative control')
require(data('ddp/gradient')['gradient_max_abs'] < 1e-6, 'gradient mismatch')
print('DDP: two ranks, six resumed updates each')

gen=data('logs/generation')
cases=gen['cases']
require(gen['embeddings']==[2,226,4096] and gen['latent']==[1,5,16,24,40], 'input shape')
require(len(cases)==5, 'missing case')
for name,x in cases.items():
    n=x['steps']
    batch=1 if x['split'] else 2
    require(x['timesteps']==list(range(999,-1,-1000//n)),name+' schedule')
    require(x['forward_calls']*batch==2*n,name+' branch count')
    require(x['shapes']==dict(joint=[batch,1426,1920],projected=[batch,1200,64]),name+' tokens')
    require(x['decoded']==[1,3,17,192,320],name+' output shape')
    print(name, x['forward_calls'], 'calls', round(x['denoise_s'],2), 's')
for name in ['10-6-split','10-6-repeat']:
    for field in ['latent_sha256','rgb_sha256','mp4_sha256']:
        require(cases[name][field]==cases['10-6'][field],name+' '+field)
require(sum(x['bytes'] for x in data('weights')['files'])==13775527819,'manifest size')
colors=data('logs/colors')
for name in ['20-6','10-3']:
    require([i for i,v in enumerate(colors[name]['red']) if v]==[7,8,13,14,15,16],name+' red counts')
    require(max(colors[name]['blue'])==0,name+' blue counts')
print('Recorded shapes, schedules, checksums and color counts agree.')
