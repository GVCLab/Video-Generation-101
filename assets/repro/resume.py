"""Two CPU ranks. Run with torchrun --master-addr=127.0.0.1 --nproc-per-node=2 resume.py DIR train|resume|no-rng.
The input DIR must belong to this experiment. A fresh directory prevents stale state.
"""
import argparse
import copy
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

args = argparse.ArgumentParser()
args.add_argument('directory',type=Path)
args.add_argument('mode',choices=['train','resume','no-rng'])
opt=args.parse_args()
path=opt.directory
path.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
dist.init_process_group('gloo')
rank,world=dist.get_rank(),dist.get_world_size()
assert world==2
torch.manual_seed(101)
net=DDP(nn.Sequential(nn.Conv3d(2,8,3,padding=1),nn.SiLU(),nn.Conv3d(8,1,1)))
adam=torch.optim.AdamW(net.parameters(),lr=0.003)
schedule=torch.optim.lr_scheduler.StepLR(adam,step_size=3,gamma=0.8)
torch.manual_seed(123+rank)
statefile=path/f'rank-{rank}.pt'
trace=[]
start=0
if opt.mode!='train':
    state=torch.load(statefile,map_location='cpu',weights_only=True)
    assert (state['rank'],state['world'])==(rank,world)
    net.module.load_state_dict(state['net'])
    adam.load_state_dict(state['adam'])
    schedule.load_state_dict(state['lr'])
    start=state['cursor']
    if opt.mode=='resume':
        torch.set_rng_state(state['rng'])

def batch(index):
    # One generated clip per microbatch. Shapes B,C,T,H,W.
    n=3+(index*3+rank*2)%5
    t,y,x=torch.meshgrid(torch.arange(7),torch.arange(8),torch.arange(8),indexing='ij')
    center=1+torch.randint(0,6,()).item()
    clean=((x-t).square()+(y-center).square()<=2).float()[None,None]
    noise=torch.randn_like(clean)
    s=torch.rand(())
    mask=(t<n)[None,None]
    z=((1-s)*noise+s*clean)*mask
    return torch.cat((z,s*mask),dim=1),clean-noise,mask

def total(batch):
    return sum(int(m.sum()) for _,_,m in batch)

def loss_sum(model,b):
    z,target,mask=b
    return ((model(z)-target).square()*mask).sum()

def digest(tensors):
    h=hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

def params():
    return torch.cat([p.detach().flatten() for p in net.parameters()])

for step in range(start,12):
    batches=[batch(step*2+i) for i in range(2)]
    count=torch.tensor(total(batches))
    dist.all_reduce(count)
    adam.zero_grad(set_to_none=True)
    value=torch.zeros(())
    for i,b in enumerate(batches):
        with (net.no_sync() if i==0 else nullcontext()):
            loss=loss_sum(net,b)
            value+=loss.detach()
            (loss*world/count).backward()
    dist.all_reduce(value)
    if step==0:
        # Independent check against the concatenated global objective.
        all_batches=[None]*world
        dist.all_gather_object(all_batches,batches)
        ref=copy.deepcopy(net.module)
        ref.zero_grad(set_to_none=True)
        (sum(loss_sum(ref,b) for group in all_batches for b in group)/count).backward()
        error=max(float((p.grad-q.grad).abs().max()) for p,q in zip(net.parameters(),ref.parameters()))
        assert error<1e-6
        if rank==0:
            (path/'gradient.json').write_text(json.dumps(dict(local_counts=list(map(total,all_batches)),
              global_count=int(count),gradient_max_abs=error),indent=2))
    lr=adam.param_groups[0]['lr']
    adam.step()
    schedule.step()
    trace.append(dict(update=step+1,n=int(count),lr=lr,loss=float(value/count),
                      input_sha256=digest(t for b in batches for t in b),model_sha256=digest([params()])))
    if step==5:
        torch.save(dict(cursor=step+1,rank=rank,world=world,rng=torch.get_rng_state(),
                        net=net.module.state_dict(),adam=adam.state_dict(),lr=schedule.state_dict()),statefile)
    if step>=6:
        target=path/f'update-{step+1}-{rank}.pt'
        if opt.mode=='train':
            torch.save(params(),target)
        else:
            err=(params()-torch.load(target,weights_only=True)).abs().max().item()
            if opt.mode=='resume':
                assert err==0,err
            else:
                trace[-1]['parameter_max_abs']=err
                if step==6:
                    baseline=json.loads((path/f'train-{rank}.json').read_text())[6]
                    assert trace[-1]['input_sha256']!=baseline['input_sha256'] and err>0
report=path/f'{opt.mode}-{rank}.json'
report.write_text(json.dumps(trace,indent=2)+'\n')
if opt.mode=='resume':
    assert trace==json.loads((path/f'train-{rank}.json').read_text())[start:]
dist.barrier()
if rank==0:
    right=json.loads((path/f'{opt.mode}-1.json').read_text())
    assert all(a['model_sha256']==b['model_sha256'] for a,b in zip(trace,right))
    print(torch.__version__,opt.mode,trace[-1],flush=True)
dist.destroy_process_group()
