"""Paired GenImage perturbation experiment using Phase 1 CLS and Phase 2A statistics."""
import argparse
import io
import json
from pathlib import Path

from phase2a import core, ABLATIONS, normalize
from backbone import Backbone, DINO_BACKBONES
from compare_combinations import PAIRS
from progress import Progress
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, ImageFilter
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

CONDITIONS = ['original', *[f'jpeg{q}' for q in (100,95,85,70,50)],
              *[f'resize{n}' for n in (384,256,128,64)],
              'blur0.5','blur1','blur2','crop','padding',
              'resize256_jpeg95','resize256_jpeg85','resize128_jpeg85','crop_jpeg85','blur1_jpeg85']
BILINEAR = Image.Resampling.BILINEAR

def transform(im, condition):
    im = ImageOps.exif_transpose(im).convert('RGB')
    ops = condition.split('_')
    if 'crop' in ops:
        im = ImageOps.fit(im, (512,512), method=BILINEAR)
    elif 'padding' in ops:
        im = ImageOps.pad(im, (512,512), method=BILINEAR, color=(128,128,128))
    else:
        im = im.resize((512,512), BILINEAR)
    for op in ops:
        if op.startswith('resize'):
            n = int(op[6:])
            im = im.resize((n,n), BILINEAR).resize((512,512), BILINEAR)
        elif op.startswith('blur'):
            im = im.filter(ImageFilter.GaussianBlur(float(op[4:])))
        elif op.startswith('jpeg'):
            buf = io.BytesIO()
            im.save(buf, format='JPEG', quality=int(op[4:]), subsampling=0)
            buf.seek(0)
            with Image.open(buf) as decoded:
                im = decoded.convert('RGB')
    return torch.from_numpy(np.array(im, dtype=np.float32)/255).permute(2,0,1)

class Views(Dataset):
    def __init__(self, rows, condition):
        self.paths = rows.path.tolist()
        self.condition = condition
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return i, transform(im, self.condition)

def measure(cls):
    def gram(x):
        return (x @ x.transpose(1,2)).cpu().numpy().astype(np.float64)
    u = gram(normalize(cls.diff(dim=1)))
    g = gram(normalize(normalize(cls).diff(dim=1)))
    stats, depth, e, v = core(g)
    stats['unit_adj'] = u.diagonal(1,axis1=1,axis2=2).mean(1)
    stats['unit_rank'] = np.trace(u,axis1=1,axis2=2)/np.linalg.eigvalsh(u)[:,-1]
    keep = ABLATIONS['drop_04']
    sub = g[:,keep][:,:,keep]
    stats['drop_04_adj'] = sub.diagonal(1,axis1=1,axis2=2)[:,np.diff(keep)==1].mean(1)
    stats['drop_04_rank'] = np.trace(sub,axis1=1,axis2=2)/np.linalg.eigvalsh(sub)[:,-1]
    energy = e/e.sum(1,keepdims=True)
    stats['effective_rank'] = np.exp(-(energy*np.log(np.maximum(energy,1e-30))).sum(1))
    stats['participation_ratio'] = 1/(energy**2).sum(1)
    a = v[:,:,:3]*np.sqrt(e[:,None,:3])
    products = a[:,:-1]*a[:,1:]
    for k in range(3):
        stats[f'pc{k+1}_adj'] = products[:,:,k].mean(1)
        stats[f'pc{k+1}_flip_rate'] = (products[:,:,k]<0).mean(1)
        depth[f'pc{k+1}_projection_squared'] = a[:,:,k]**2
        depth[f'pc{k+1}_adjacent'] = products[:,:,k]
    stats['pc23_adj'] = stats['pc2_adj']+stats['pc3_adj']
    stats['late_adj'] = depth['adjacent'][:,-4:].mean(1)
    stats['late_pc2_adj'] = products[:,-4:,1].mean(1)
    for k in range(5):
        stats[f'energy{k+1}'] = energy[:,k]
    loo = []
    for i in range(23):
        keep = np.delete(np.arange(23),i)
        ev, vec = np.linalg.eigh(g[:,keep][:,:,keep])
        loo.append((g[:,i,keep]*vec[:,:,-1]).sum(1)**2/ev[:,-1])
    stats['loo_pc1_energy'] = np.mean(loo,axis=0)
    return pd.DataFrame(stats), {**depth, 'gram':g}

def atomic_csv(frame,path):
    temporary = path.with_name(path.name+'.tmp')
    frame.to_csv(temporary,index=False,compression='gzip' if path.suffix=='.gz' else None)
    temporary.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('outputs/phase1'))
    p.add_argument('--output',type=Path,default=Path('outputs/phase2b'))
    p.add_argument('--samples',type=int,default=2000,help='images per generator and label')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=1000)
    args=p.parse_args()
    assert args.samples>=5 and args.bootstrap>0
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    root=args.run
    manifest=pd.read_csv(root/'manifest.csv')
    assert manifest.path.is_unique and set(manifest.label)=={'real','fake'}
    rng=np.random.default_rng(42)
    ids=np.sort(np.concatenate([rng.choice(group.index,round(args.samples*.4) if split=='exploration' else args.samples-round(args.samples*.4),replace=False)
        for (split,_,_),group in manifest.groupby(['split','generator','label'])]))
    rows=manifest.loc[ids].reset_index(names='manifest_index')
    assert len(rows)==args.samples*2*manifest.generator.nunique()
    c1=json.loads((root.parent/(root.name+'_combinations')/'complete.json').read_text())
    c2=json.loads((root.parent/'phase2a'/'complete.json').read_text())
    config=dict(source=str(root.resolve()),samples=args.samples,conditions=CONDITIONS,seed=42,phase1=c1,phase2a=c2,bootstrap=args.bootstrap)
    config_path=out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Output configuration differs')
    config_path.write_text(json.dumps(config,indent=2))
    atomic_csv(rows,out/'manifest.csv')
    device='cuda:0'
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent/'.env')
    model=None
    groups=list(rows.groupby(['split','generator','label']).groups.items())
    group_index=np.zeros(len(rows),dtype=int)
    for j,(_,idx) in enumerate(groups): group_index[idx]=j
    def add_scores(df):
        for name,cols in {**PAIRS,'B_drop4':('drop_04_adj','drop_04_rank')}.items():
            cfg=c2 if name=='B_drop4' else c1
            df[name]=-sum((df[col]-cfg['mean'][col])/cfg['sample_std'][col] for col in cols)/2
        for name,col,sign in [('adj','angular_adj',-1),('rank','angular_rank',-1),('pc23','pc23_adj',-1),('residual','residual_adj',-1),('loo','loo_pc1_energy',1)]:
            df[name]=sign*df[col]
        return df
    for condition in CONDITIONS:
        folder=out/condition
        folder.mkdir(exist_ok=True)
        final=folder/'complete.json'
        if final.exists():
            print('Skipping completed',condition,flush=True)
            continue
        progress=Progress(condition,len(rows),'images')
        pieces=[]
        sums={}
        seen=np.zeros(len(rows),bool)
        def consume(pos,cls):
            assert not seen[pos].any() and len(np.unique(pos))==len(pos)
            stats,depth=measure(cls)
            stats.insert(0,'row',pos)
            pieces.append(stats)
            for j in np.unique(group_index[pos]):
                mask=group_index[pos]==j
                for name,array in depth.items():
                    key=(int(j),name)
                    sums[key]=sums.get(key,0)+array[mask].sum(0)
            seen[pos]=True
            progress.update(int(seen.sum()))
        with torch.inference_mode():
            if condition=='original':
                lookup=np.full(len(manifest),-1,dtype=int)
                lookup[ids]=np.arange(len(ids))
                for path in sorted((root/'features').glob('*.npz')):
                    with np.load(path) as data:
                        pos=lookup[data['indices']]
                        mask=pos>=0
                        if mask.any():
                            consume(pos[mask],torch.from_numpy(data['cls'][mask]).to(device))
            else:
                if model is None: model=Backbone(device,backbone='vit-l')
                loader=DataLoader(Views(rows,condition),batch_size=args.batch_size,num_workers=args.workers,pin_memory=True)
                for pos,images in loader:
                    _,_,cls=model.forward_with_block_cls((images.to(device)-model.mean)/model.std)
                    consume(pos.numpy(),cls)
        assert seen.all(),f'Missing images in {condition}'
        data=add_scores(pd.concat(pieces).sort_values('row').reset_index(drop=True))
        assert np.isfinite(data.drop(columns=['pc1_flip_rate_strong']).to_numpy()).all()
        atomic_csv(data,folder/'per_image.csv.gz')
        records=[]
        for (j,name),array in sums.items():
            key,idx=groups[j]
            for coord,value in np.ndenumerate(array/len(idx)):
                records.append((*key,name,','.join(str(i+1) for i in coord),value))
        atomic_csv(pd.DataFrame(records,columns=['split','generator','label','metric','position','mean']),folder/'structure.csv')
        final.write_text(json.dumps({'images':len(rows),'condition':condition}))
    analyze(out,rows,c1,c2,args.bootstrap)

def analyze(out,rows,c1,c2,repeats):
    names=[*PAIRS,'B_drop4','adj','rank','pc23','residual','loo']
    data={name:pd.read_csv(out/name/'per_image.csv.gz') for name in CONDITIONS}
    base=data['original']
    assert all(v.row.equals(base.row) and len(v)==len(rows) for v in data.values())
    cuts={name:base.loc[(rows.split=='exploration')&(rows.label=='real'),name].quantile([.95,.99]).to_numpy() for name in names}
    for name in [*PAIRS,'B_drop4']:
        cfg=c2 if name=='B_drop4' else c1
        key='drop_04' if name=='B_drop4' else name
        cuts[name]=[cfg['exploration_real_thresholds'][key][str(q)] for q in (.95,.99)]
    tables=[]
    changes=[]
    boot=[]
    rng=np.random.default_rng(42)
    primary=['B','B_drop4','pc1_energy','pc23_adj','late_adj','pc1_adj']
    for split,part in rows.groupby('split'):
        for gen,group in [('all',part),*part.groupby('generator')]:
            idx=group.index
            y=group.label.eq('fake').to_numpy()
            for cond,frame in data.items():
                for name in names:
                    score=frame.loc[idx,name].to_numpy()
                    fpr,tpr,_=roc_curve(y,score,drop_intermediate=False)
                    matched=[tpr[fpr<=q].max() for q in (.01,.05)]
                    area=np.sum(np.maximum(0,np.minimum(fpr[1:],.05)-fpr[:-1])*tpr[:-1])/.05
                    flags=score[:,None]>cuts[name]
                    tables.append((split,gen,cond,name,roc_auc_score(y,score),*matched,area,*flags[~y].mean(0),*flags[y].mean(0)))
                delta=frame.loc[idx].drop(columns='row')-base.loc[idx].drop(columns='row')
                for name in delta.columns:
                    r,f=delta.loc[~y,name].mean(),delta.loc[y,name].mean()
                    changes.append((split,gen,cond,name,r,f,f-r,frame.loc[idx[y],name].mean()-frame.loc[idx[~y],name].mean()))
                if gen=='all' and split=='validation' and cond!='original':
                    clusters=[g.index.to_numpy() for _,g in group.groupby(['generator','label'])]
                    a=frame[primary].to_numpy()
                    b=base[primary].to_numpy()
                    draws=[]
                    for _ in range(repeats):
                        sample=np.concatenate([rng.choice(c,len(c),replace=True) for c in clusters])
                        pos=rows.label.iloc[sample].eq('fake').to_numpy()
                        diff=a[sample]-b[sample]
                        draws.append([roc_auc_score(pos,a[sample,j])-roc_auc_score(pos,b[sample,j]) for j in (0,1)]+list(diff[pos,2:].mean(0)-diff[~pos,2:].mean(0)))
                    for name,lo,hi in zip(primary,*np.quantile(draws,[.025,.975],axis=0)):
                        boot.append((cond,name,lo,hi))
                    print('Bootstrap complete',cond,flush=True)
    table=pd.DataFrame(tables,columns=['split','generator','condition','score','auroc','tpr1_matched','tpr5_matched','mean_tpr_0_5','fixed_fpr5','fixed_fpr1','fixed_tpr5','fixed_tpr1'])
    atomic_csv(table,out/'scores.csv')
    grouped=table[table.generator!='all'].groupby(['split','condition','score']).auroc.agg(['mean','min']).reset_index()
    atomic_csv(grouped,out/'macro_worst.csv')
    atomic_csv(pd.DataFrame(changes,columns=['split','generator','condition','metric','real_change','fake_change','interaction','gap']),out/'paired_changes.csv')
    atomic_csv(pd.DataFrame(boot,columns=['condition','metric','lo95','hi95']),out/'bootstrap.csv')
    jpeg=CONDITIONS[:6]
    records=[]
    for split,part in rows.groupby('split'):
        for gen,group in [('all',part),*part.groupby('generator')]:
            r=group.index[group.label=='real']; f=group.index[group.label=='fake']
            for rc in jpeg:
                for fc in jpeg:
                    for name in ['B','B_drop4']:
                        value=np.r_[data[rc].loc[r,name],data[fc].loc[f,name]]
                        records.append((split,gen,rc,fc,name,roc_auc_score(np.r_[np.zeros(len(r)),np.ones(len(f))],value)))
    atomic_csv(pd.DataFrame(records,columns=['split','generator','real_condition','fake_condition','score','auroc']),out/'jpeg_cross.csv')
    plot=table[(table.split=='validation')&(table.generator=='all')].pivot(index='condition',columns='score',values='auroc').loc[CONDITIONS]
    ax=plot[['B','B_drop4','pc23','loo']].plot.bar(figsize=(13,5),rot=60)
    ax.set_ylabel('AUROC')
    plt.tight_layout()
    plt.savefig(out/'comparison.png',dpi=150)
    plt.close()
    (out/'complete.json').write_text(json.dumps({'images':len(rows),'conditions':CONDITIONS,'bootstrap':repeats},indent=2))

if __name__=='__main__':
    main()
