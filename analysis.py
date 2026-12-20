"""Analyze either frozen split; all scores retain Fake=1 direction."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from spectral import matrices, spectral, direction, normalize
from progress import Progress


def auc(y, x):
    n = int(y.sum())
    if n == 0 or n == len(y):
        raise ValueError('AUROC requires both labels')
    shape = x.shape[1:]
    flat = x.reshape(len(y), -1)
    result = np.empty(flat.shape[1])
    # Bound scipy rank workspace for large block-by-rank arrays.
    for start in range(0, flat.shape[1], 16):
        end = min(start+16, flat.shape[1])
        ranks = rankdata(flat[:, start:end], axis=0)
        result[start:end] = (ranks[y].sum(axis=0)-n*(n+1)/2)/(n*(len(y)-n))
    return result.reshape(shape)


def plot(path, arrays, title, heat=False):
    fig, axes = plt.subplots(1,len(arrays),figsize=(5*len(arrays),4),squeeze=False)
    for ax,(name,a) in zip(axes[0],arrays.items()):
        if heat:
            im = ax.imshow(a,aspect='auto',cmap='coolwarm' if name=='difference' else 'viridis')
            fig.colorbar(im,ax=ax)
        else:
            for label,values in a.items():
                ax.plot(np.arange(1,len(values)+1),values,label=label)
            ax.legend()
        ax.set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path,dpi=140)
    plt.close(fig)


def summarize(frame, scores, output, bootstrap, seed):
    rng = np.random.default_rng(seed)
    records = []
    for name, group in [('all',frame),*frame.groupby('generator')]:
        ids = group.index.to_numpy()
        y = group.label.to_numpy()=='fake'
        a = scores.iloc[ids].to_numpy()
        real,fake = a[~y],a[y]
        aa = auc(y,a)
        # Stratified image bootstrap; same resamples for every statistic.
        boot = []
        progress = Progress(f'Bootstrap {name}', bootstrap, 'repeats')
        for repeat in range(bootstrap):
            r = real[rng.integers(len(real),size=len(real))]
            f = fake[rng.integers(len(fake),size=len(fake))]
            boot.append(auc(np.r_[np.zeros(len(r),bool),np.ones(len(f),bool)],np.concatenate([r,f])))
            progress.update(repeat+1)
        ci = np.quantile(boot,[.025,.975],axis=0) if boot else np.full((2,a.shape[1]),np.nan)
        pooled = np.sqrt(((len(real)-1)*real.var(0,ddof=1)+(len(fake)-1)*fake.var(0,ddof=1))/(len(a)-2))
        effect = np.divide(fake.mean(0)-real.mean(0),pooled,out=np.zeros_like(pooled),where=pooled>0)
        for j, metric in enumerate(scores.columns):
            row = dict(generator=name,metric=metric,auroc=aa[j],ci_low=ci[0,j],ci_high=ci[1,j],cohen_d=effect[j])
            for label,x in [('real',real),('fake',fake)]:
                row.update({label+'_mean':x[:,j].mean(),label+'_std':x[:,j].std(ddof=1),
                            label+'_median':np.median(x[:,j]),label+'_iqr':np.quantile(x[:,j],.75)-np.quantile(x[:,j],.25)})
            records.append(row)
    df = pd.DataFrame(records)
    df.to_csv(output/'summary.csv',index=False)
    df[df.generator!='all'].pivot(index='metric',columns='generator',values='auroc').to_csv(output/'generator_auroc.csv')
    df[df.generator!='all'].groupby('metric').auroc.mean().rename('macro_auroc').to_csv(output/'macro_auroc.csv')
    scores.corr().to_csv(output/'pearson.csv')
    scores.corr(method='spearman').to_csv(output/'spearman.csv')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path('outputs/phase1'))
    p.add_argument('--split',choices=['exploration','validation'],default='exploration')
    p.add_argument('--bootstrap',type=int,default=200)
    p.add_argument('--shuffle',type=int,default=100)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cuda:0','cpu'],default='cuda:0')
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    manifest = pd.read_csv(args.output/'manifest.csv')
    selected = np.flatnonzero(manifest.split.to_numpy()==args.split)
    frame = manifest.iloc[selected].reset_index(drop=True)
    out = args.output/args.split
    out.mkdir(exist_ok=True)
    completion = out/'complete.json'
    run_config = dict(split=args.split, bootstrap=args.bootstrap, shuffle=args.shuffle, seed=args.seed,
                      images=len(frame), schema=3)
    required = ['per_image.csv','summary.csv','generator_auroc.csv','macro_auroc.csv',
                'pearson.csv','spearman.csv','shuffle_summary.csv']
    if args.shuffle and all(len(sub)>=23 for _,sub in frame.groupby(['generator','label'])):
        required += ['shuffle_comparison.csv','shuffle_differences.csv']
    if (completion.exists() and json.loads(completion.read_text()) == run_config
            and all((out/name).is_file() for name in required)):
        print(f'[Analysis] Already complete: {out}', flush=True)
        return
    completion.unlink(missing_ok=True)
    figures = out/'figures' 
    figures.mkdir(exist_ok=True)
    positions = np.full(len(manifest),-1)
    positions[selected]=np.arange(len(frame))
    results = {}
    seen = np.zeros(len(frame),bool)
    feature_shards = []
    def put(key, value, idx):
        a = value.detach().cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError(f'Nonfinite metric {key} at manifest row {selected[idx[0]]}')
        if key not in results:
            results[key]=np.empty((len(frame),*a.shape[1:]),dtype=np.float32)
        results[key][idx]=a
    print(f'[Analysis] {args.split}: {len(frame):,} images', flush=True)
    progress = Progress('Spectral analysis', len(frame), 'images')
    processed = 0
    for path in sorted((args.output/'features').glob('*.npz')):
        with np.load(path) as z:
            shard_indices=z['indices']
            idx = positions[shard_indices]
            mask = idx>=0
            idx=idx[mask]
            if not len(idx): continue
            feature_shards.append((path, shard_indices))
            if seen[idx].any(): raise ValueError('Duplicate cache indices')
            c=torch.from_numpy(z['cls'][mask]).to(args.device)
            seen[idx]=True
        d=c.diff(dim=1)
        put('baseline/cls_norm',c.norm(dim=-1),idx)
        put('baseline/delta_norm',d.norm(dim=-1),idx)
        put('baseline/path_length',d.norm(dim=-1).sum(-1),idx)
        put('baseline/displacement',(c[:,-1]-c[:,0]).norm(dim=-1),idx)
        put('baseline/adjacent_cls',(normalize(c)[:,1:]*normalize(c)[:,:-1]).sum(-1).mean(-1),idx)
        for name,x in matrices(c).items():
            stats,s,e,ce,err,g=spectral(x)
            for k,val in stats.items(): put(name+'/'+k,val,idx)
            for k,val in [('singular',s),('energy',e),('cumulative',ce),('reconstruction',1-ce),('block_error',err)]:
                put(name+'/'+k,val,idx)
            if name=='unit_delta':
                put('gram',g,idx)
                stats,lag=direction(g)
                for k,val in stats.items(): put('direction/'+k,val,idx)
                for k,val in lag.items(): put('lag/'+k,val,idx)
        processed += len(idx)
        progress.update(processed)
    if not seen.all(): raise ValueError('Missing cached images')
    scalar={}
    for k,a in results.items():
        if a.ndim==1: scalar[k]=a
        elif k.startswith('baseline/'):
            scalar[k+'_mean']=a.mean(1)
    scores=pd.DataFrame(scalar)
    pd.concat([frame,scores],axis=1).to_csv(out/'per_image.csv',index=False)
    print('[Summary] Computing statistics and bootstrap intervals...', flush=True)
    summarize(frame,scores,out,args.bootstrap,args.seed)
    plot_groups = [('all',frame), *frame.groupby('generator')]
    matrix_count = sum(a.ndim > 1 for a in results.values()) + 2
    plot_progress = Progress('Figures and matrix statistics', len(plot_groups)*matrix_count, 'matrices')
    plotted = 0
    for group, sub in plot_groups:
        print(f'[Figures] {group}', flush=True)
        folder=figures/group
        folder.mkdir(exist_ok=True)
        ids=sub.index.to_numpy()
        y=sub.label.to_numpy()=='fake'
        table=[]
        for key,a in results.items():
            if a.ndim==1: continue
            variants = [(key,a)]
            if key=='gram': variants += [('gram_absolute',a),('gram_squared',a)]
            for name,arr in variants:
                arr=arr if group=='all' else arr[ids]
                if name=='gram_absolute': arr=np.abs(arr)
                elif name=='gram_squared': arr=arr*arr
                r,f=arr[~y],arr[y]
                rm,fm=r.mean(0),f.mean(0)
                av=auc(y,arr)
                sd=np.sqrt(((len(r)-1)*r.var(0,ddof=1)+(len(f)-1)*f.var(0,ddof=1))/(len(arr)-2))
                effect=np.divide(fm-rm,sd,out=np.zeros_like(sd),where=sd>0)
                for ix in np.ndindex(rm.shape):
                    table.append([name,*[i+1 for i in ix],rm[ix],fm[ix],av[ix],effect[ix]] if len(ix)==2 else [name,ix[0]+1,0,rm[ix],fm[ix],av[ix],effect[ix]])
                filename=name.replace('/','_')
                if arr.ndim==3:
                    plot(folder/(filename+'.png'),{'real':rm,'fake':fm,'difference':fm-rm,'AUROC':av,'effect':effect},name,True)
                else:
                    plot(folder/(filename+'.png'),{'mean':{'real':rm,'fake':fm},'difference':{'fake-real':fm-rm},'AUROC':{'AUROC':av}},name)
                    if name.endswith('/singular'):
                        plot(folder/(filename+'_log.png'),{'log spectrum':{'real':np.log10(rm.clip(1e-12)),'fake':np.log10(fm.clip(1e-12))}},name)
                plotted += 1
                plot_progress.update(plotted)
        pd.DataFrame(table,columns=['metric','row','column','real_mean','fake_mean','auroc','cohen_d']).to_csv(folder/'matrix_statistics.csv',index=False)
        for metric in ('effective_rank','participation_ratio','stable_rank','energy_effective_rank'):
            fig,ax=plt.subplots(figsize=(7,4))
            values=results['unit_delta/'+metric][ids]
            ax.hist(values[~y],bins=30,density=True,alpha=.55,label='real')
            ax.hist(values[y],bins=30,density=True,alpha=.55,label='fake')
            ax.set_title(metric)
            ax.legend()
            fig.tight_layout()
            fig.savefig(folder/(metric+'_distribution.png'),dpi=140)
            plt.close(fig)
    # Shuffle each group with cyclic shifts of one random permutation: distinct
    # source images in each row, exact preservation of every layer marginal.
    rng=np.random.default_rng(args.seed)
    records=[]
    shuffle_groups = [(key, sub) for key, sub in frame.groupby(['generator','label']) if len(sub)>=23 and args.shuffle]
    shuffle_progress = Progress('Shuffle overall', len(shuffle_groups)*args.shuffle, 'repeats')
    shuffled = 0
    for (generator,label),sub in shuffle_groups:
        ids=sub.index.to_numpy()
        group=np.empty((len(ids),23,1024),dtype=np.float32)
        group_positions=np.full(len(manifest),-1,dtype=np.int64)
        group_positions[selected[ids]]=np.arange(len(ids))
        loaded=np.zeros(len(ids),dtype=bool)
        for path, shard_indices in feature_shards:
            local=group_positions[shard_indices]
            mask=local>=0
            if not mask.any():
                continue
            with np.load(path) as z:
                c=torch.from_numpy(z['cls'][mask])
            group[local[mask]]=normalize(c.diff(dim=1)).numpy()
            loaded[local[mask]]=True
        if not loaded.all():
            raise ValueError(f'Missing shuffle features for {generator}/{label}')
        group_progress = Progress(f'Shuffle {generator}/{label}', args.shuffle, 'repeats')
        for repeat in range(args.shuffle):
            perm=rng.permutation(len(ids))
            shifts=rng.choice(len(ids),23,replace=False)
            aggregates={}
            for start in range(0,len(ids),256):
                rows=np.arange(start,min(start+256,len(ids)))
                source=perm[(rows[:,None]+shifts[None,:])%len(ids)]
                u=torch.from_numpy(group[source,np.arange(23)]).to(args.device)
                stat,_,_,cum,_,g=spectral(u)
                ds,lag=direction(g)
                values={**stat,**ds,'cumulative':cum,**{'lag_'+k:v for k,v in lag.items()}}
                for k,v in values.items():
                    aggregates[k]=aggregates.get(k,0)+v.sum(0).cpu().numpy()
            for k,v in aggregates.items():
                for i,val in enumerate(np.atleast_1d(v/len(ids))):
                    records.append((generator,label,repeat,k,i+1,float(val)))
            shuffled += 1
            group_progress.update(repeat+1)
            shuffle_progress.update(shuffled)
        # Persist accumulated shuffle results at group boundaries.
        pd.DataFrame(records,columns=['generator','label','repeat','metric','position','mean']).to_csv(out/'shuffle_summary.partial.csv',index=False)
        print('Shuffle complete',generator,label,flush=True)
    shuffled_frame = pd.DataFrame(records,columns=['generator','label','repeat','metric','position','mean'])
    shuffled_frame.to_csv(out/'shuffle_summary.csv',index=False)
    (out/'shuffle_summary.partial.csv').unlink(missing_ok=True)
    if not shuffled_frame.empty:
        original=[]
        for (generator,label),sub in frame.groupby(['generator','label']):
            ids=sub.index.to_numpy()
            for metric in shuffled_frame.metric.unique():
                if metric.startswith('lag_'):
                    key='lag/'+metric[4:]
                elif metric=='cumulative' or 'rank' in metric or metric=='participation_ratio' or metric in ('r80','r90','r95','r99'):
                    key='unit_delta/'+metric
                else:
                    key='direction/'+metric
                for i,value in enumerate(np.atleast_1d(results[key][ids].mean(0))):
                    original.append((generator,label,metric,i+1,float(value)))
        original=pd.DataFrame(original,columns=['generator','label','metric','position','original_mean'])
        keys=['generator','label','metric','position']
        compare=shuffled_frame.groupby(keys)['mean'].agg(shuffle_mean='mean',shuffle_std='std').reset_index().merge(original,on=keys)
        compare.to_csv(out/'shuffle_comparison.csv',index=False)
        differences=compare.pivot(index=['generator','metric','position'],columns='label',values=['original_mean','shuffle_mean'])
        delta=pd.DataFrame({'original_fake_minus_real':differences['original_mean']['fake']-differences['original_mean']['real'],
                            'shuffle_fake_minus_real':differences['shuffle_mean']['fake']-differences['shuffle_mean']['real']})
        delta.to_csv(out/'shuffle_differences.csv')
        for metric in ('effective_rank','participation_ratio','squared_mean','squared_far'):
            sub=delta.xs(metric,level='metric').reset_index()
            fig,ax=plt.subplots(figsize=(10,4))
            x=np.arange(len(sub))
            ax.bar(x-.2,sub.original_fake_minus_real,.4,label='original')
            ax.bar(x+.2,sub.shuffle_fake_minus_real,.4,label='shuffle')
            ax.set_xticks(x,sub.generator,rotation=35,ha='right')
            ax.axhline(0,color='black',linewidth=.8)
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures/('shuffle_'+metric+'.png'),dpi=140)
            plt.close(fig)
    # Remove obsolete, reproducible intermediates from earlier versions only.
    for filename in ('updates.npy','matrices.npz','matrices.partial'):
        (out/filename).unlink(missing_ok=True)
    temporary=completion.with_suffix('.tmp')
    temporary.write_text(json.dumps(run_config,indent=2))
    temporary.replace(completion)
    print('Analysis complete:',out,flush=True)


if __name__=='__main__':
    main()
