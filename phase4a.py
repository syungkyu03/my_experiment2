"""Phase 4A: common depth directions and within-image angular dynamics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from spectral import normalize
from progress import Progress

CONDITIONS = ('original','jpeg95','jpeg85','jpeg70','resize256',
              'resize256_jpeg85','crop','blur1')
DEVICE = 'cuda:0'


def load_updates(folder, n):
    # One condition at a time, CPU storage, bounded GPU batches.
    updates = np.empty((n,23,1024), np.float32)
    seen = np.zeros(n, bool)
    progress = Progress(str(folder), n, 'images')
    for path in sorted(folder.glob('*.npz')):
        with np.load(path, allow_pickle=False) as z:
            ids, cls = z['indices'], z['cls']
        if (ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in 'iu'
                or ids.min() < 0 or ids.max() >= n or len(np.unique(ids)) != len(ids)
                or seen[ids].any() or cls.shape != (len(ids),24,1024)
                or not np.isfinite(cls).all()):
            raise ValueError(f'Invalid CLS shard {path}')
        for start in range(0,len(ids),128):
            sl = slice(start,start+128)
            x = torch.as_tensor(cls[sl],device=DEVICE,dtype=torch.float32)
            updates[ids[sl]] = normalize(normalize(x).diff(dim=1)).cpu().numpy()
        seen[ids] = True
        progress.update(int(seen.sum()))
    if not seen.all():
        raise ValueError(f'Missing {int((~seen).sum())} rows in {folder}')
    return updates


def moments(u, ids):
    total = np.zeros((23,1024),np.float64)
    same = np.zeros((23,23),np.float64)
    for start in range(0,len(ids),256):
        x = torch.as_tensor(u[ids[start:start+256]],device=DEVICE)
        total += x.sum(0,dtype=torch.float64).cpu().numpy()
        same += (x @ x.transpose(1,2)).sum(0,dtype=torch.float64).cpu().numpy()
    return total/len(ids), same/len(ids)


def groups(rows):
    real = rows.label.eq('real').to_numpy()
    yield 'all', np.flatnonzero(real), np.flatnonzero(~real)
    for gen in sorted(rows.loc[~real,'generator'].unique()):
        g = rows.generator.eq(gen).to_numpy()
        yield gen, np.flatnonzero(real & g) if (real & g).any() else np.flatnonzero(real), np.flatnonzero(~real & g)


def templates(u, rows, ids):
    part = rows.iloc[ids]
    result = {}
    for label in ('real','fake'):
        result[label] = moments(u,ids[part.label.eq(label).to_numpy()])[0]
    result['pooled'] = (result['real']+result['fake'])/2
    for (label,gen), group in part.groupby(['label','generator']):
        result[(label,gen)] = moments(u,group.index.to_numpy())[0]
    return result


def score_geometry(x):
    gram = x @ x.transpose(1,2)
    e,v = torch.linalg.eigh(gram)
    e = e.flip(1).clamp_min(0)
    v = v.flip(2)
    a = gram.diagonal(offset=1,dim1=1,dim2=2)
    coord = v*e.sqrt()[:,None,:]
    products = (coord[:,:-1]*coord[:,1:]).mean(1)
    return torch.cat([a, a.mean(1,keepdim=True), a[:,-4:].mean(1,keepdim=True),
                      e.sum(1,keepdim=True)/e[:,:1], products[:,1:3],
                      e/e.sum(1,keepdim=True)],1)


def residual_scores(u,rows,folds,refs,source_ref,original_refs,rng):
    columns = [f'adj_{i:02}' for i in range(1,23)]+['adj','late','rank','pc2','pc3']+[f'eigen_{i:02}' for i in range(1,24)]
    tables=[]
    for fold, ids in folds:
        ref=refs[fold]
        for name in ('original','pooled','real','fake','class','generator','source_pooled','source_real','original_pooled','random'):
            modes=('raw',) if name=='original' else ('center','normalized','projection')
            for mode in modes:
                progress=Progress(f'{fold} {name}/{mode}',len(ids),'images')
                pieces=[]
                for start in range(0,len(ids),256):
                    ix=ids[start:start+256]
                    x=torch.as_tensor(u[ix],device=DEVICE)
                    if name!='original':
                        if name=='class':
                            m=np.stack([ref[l] for l in rows.label.iloc[ix]])
                        elif name=='generator':
                            m=np.stack([ref[(l,g)] for l,g in rows[['label','generator']].iloc[ix].itertuples(index=False,name=None)])
                        else:
                            m={'source_pooled':source_ref['pooled'],'source_real':source_ref['real'],
                               'original_pooled':original_refs[fold]['pooled'],
                               'random':random_direction*np.linalg.norm(ref['pooled'],axis=1,keepdims=True),'pooled':ref['pooled'],
                               'real':ref['real'],'fake':ref['fake']}[name]
                        m=torch.as_tensor(m,device=DEVICE,dtype=x.dtype)
                        if mode=='projection':
                            d=normalize(m)
                            x=normalize(x-(x*d).sum(-1,keepdim=True)*d)
                        else:
                            x=x-m
                            if mode=='normalized':
                                x=normalize(x)
                    values=score_geometry(x)
                    pieces.append(values.cpu().numpy())
                    progress.update(min(start+256,len(ids)))
                f=pd.DataFrame(np.concatenate(pieces),columns=columns)
                f.insert(0,'row',ids)
                f['fold']=fold
                f['reference']=name
                f['mode']=mode
                tables.append(f)
    return pd.concat(tables,ignore_index=True)


def summarize(u,rows,ids,reps,rng):
    # U-statistic for distinct-image pairs: exact, including finite-N correction.
    local=rows.iloc[ids].reset_index(drop=True)
    records=[]; directions=[]; means={}
    for gen,r,f in groups(local):
        for label, ii in [('real',r),('fake',f)]:
            ix=ids[ii]
            mu,same=moments(u,ix)
            n=len(ix)
            common=(n*(mu@mu.T)-same)/(n-1)
            means[(gen,label)]=mu
            for lag in range(1,23):
                for depth in range(23-lag):
                    a,b=same[depth,depth+lag],common[depth,depth+lag]
                    records.append((gen,label,lag,depth+1,n,a,b,a-b))
            for depth in range(23):
                norm=np.linalg.norm(mu[depth])
                directions.append((gen,label,depth+1,n,norm,(n*norm**2-1)/(n-1)))
    pair=[]
    for (g,l),m in means.items():
        for (g2,l2),m2 in means.items():
            norm=np.linalg.norm(m,axis=1)*np.linalg.norm(m2,axis=1)
            for d in range(23):
                pair.append((g,l,g2,l2,d+1,(m[d]@m2[d])/max(norm[d],1e-12),
                             m[d]@m2[d+1] if d<22 else np.nan))
    return (pd.DataFrame(records,columns=['generator','label','lag','depth','n','same','common','excess']),
            pd.DataFrame(directions,columns=['generator','label','depth','n','mean_norm','pair_cosine']),
            pd.DataFrame(pair,columns=['generator','label','other_generator','other_label','depth','mean_cosine','cross_adj']))


def evaluate(scores,rows,reps,rng):
    records=[]
    for (ref,mode),part in scores.groupby(['reference','mode']):
        part=part.sort_values('row')
        local=rows.iloc[part.row].reset_index(drop=True)
        for gen,r,f in groups(local):
            for metric in ('adj','late','rank','pc2','pc3'):
                v=part[metric].to_numpy()
                rv,fv=v[r],v[f]
                y=np.r_[np.zeros(len(r)),np.ones(len(f))]
                auc=roc_auc_score(y,-np.r_[rv,fv])
                sd=np.sqrt(((len(r)-1)*rv.var(ddof=1)+(len(f)-1)*fv.var(ddof=1))/(len(r)+len(f)-2))
                records.append((ref,mode,gen,metric,len(r),len(f),rv.mean(),fv.mean(),fv.mean()-rv.mean(),(fv.mean()-rv.mean())/max(sd,1e-12),auc))
    return pd.DataFrame(records,columns=['reference','mode','generator','metric','real_n','fake_n','real_mean','fake_mean','gap','cohen_d','auroc'])


def cross_image(u,rows,ids,rng,repeats):
    local=rows.iloc[ids].reset_index(drop=True)
    strata=[(key,g.index.to_numpy()) for key,g in local.groupby(['label','generator'])]
    records=[]
    for mode in ('within_generator','class_pooled','cross_generator','random_depth'):
        progress=Progress(f'Cross-image {mode}',repeats,'repeats')
        for rep in range(repeats):
            source=np.empty((len(ids),23),int)
            for (label,gen), ix in strata:
                if mode=='random_depth':
                    source[ix]=ix[:,None]
                    continue
                pool=np.flatnonzero(local.label.eq(label).to_numpy())
                if mode=='within_generator':
                    pool=ix
                if mode=='cross_generator':
                    # Consecutive depths originate from different generators where available.
                    candidates=[g for (l,k),g in strata if l==label and k!=gen]
                    if candidates:
                        for d in range(23):
                            source[ix,d]=rng.choice(candidates[d%len(candidates)],len(ix))
                        continue
                for d in range(23):
                    source[ix,d]=rng.choice(pool,len(ix))
            values=[]
            for start in range(0,len(ids),256):
                src=source[start:start+256]
                depths=np.arange(23)
                if mode=='random_depth':
                    depths=rng.random(src.shape).argsort(1)
                x=torch.as_tensor(u[ids[src],depths],device=DEVICE)
                values.append((x[:,:-1]*x[:,1:]).sum(2).mean(1).cpu().numpy())
            v=np.concatenate(values)
            for gen,r,f in groups(local):
                records.append((mode,rep,gen,v[r].mean(),v[f].mean(),
                                roc_auc_score(np.r_[np.zeros(len(r)),np.ones(len(f))],-np.r_[v[r],v[f]])))
            progress.update(rep+1)
    return pd.DataFrame(records,columns=['mode','repeat','generator','real_mean','fake_mean','auroc'])


def paired_transform(u,original,rows,ids,rng):
    records=[]
    for gen,r,f in groups(rows.iloc[ids].reset_index(drop=True)):
        for label,ii in [('real',r),('fake',f)]:
            ix=ids[ii]; other=rng.permutation(ix)
            for start in range(0,len(ix),256):
                j=ix[start:start+256]; k=other[start:start+256]
                a=torch.as_tensor(original[j],device=DEVICE)
                b=torch.as_tensor(u[j],device=DEVICE)
                c=torch.as_tensor(u[k],device=DEVICE)
                for name,z in [('same_image',b),('different_image',c)]:
                    val=(a*z).sum(-1).cpu().numpy()
                    records.extend((gen,label,name,int(row),float(v.mean())) for row,v in zip(j,val))
    return pd.DataFrame(records,columns=['generator','label','mode','row','mean_cosine'])



def bootstrap_scores(scores, rows, repeats, rng):
    # Conditional intervals: fitted direction templates remain fixed.
    blocks = scores.pivot(index='row', columns=['reference','mode'], values='adj')
    meta = rows.iloc[blocks.index]
    output = []
    for gen, r, f in groups(meta.reset_index(drop=True)):
        idx = np.r_[r,f]
        y = np.r_[np.zeros(len(r), dtype=bool),np.ones(len(f), dtype=bool)]
        if 'image_id' in meta:
            _, cluster = np.unique(meta.image_id.iloc[idx],return_inverse=True)
        else:
            cluster = np.arange(len(idx))
        n = int(cluster.max())+1
        weights = rng.multinomial(n,np.full(n,1/n),size=repeats).astype(np.int16)
        values = blocks.iloc[idx]
        baseline = None
        for key in [('original','raw'), *[k for k in values.columns if k[1]=='normalized']]:
            v = -values[key].to_numpy()
            order = np.argsort(v,kind='stable')
            ordered_y = y[order]
            ordered_cluster = cluster[order]
            # A tie block contributes half its negative weight to each positive.
            starts = np.r_[0,np.flatnonzero(np.diff(v[order]))+1]
            ends = np.r_[starts[1:],len(order)]
            aucs=[]; gaps=[]
            for start in range(0,repeats,32):
                w=weights[start:start+32,ordered_cluster].astype(np.float64)
                neg=w*(~ordered_y); pos=w*ordered_y
                neg_group=np.add.reduceat(neg,starts,axis=1)
                pos_group=np.add.reduceat(pos,starts,axis=1)
                count=np.cumsum(neg_group,axis=1)-.5*neg_group
                aucs.extend((count*pos_group).sum(1)/(neg.sum(1)*pos.sum(1)))
                gaps.extend((neg*v[order]).sum(1)/neg.sum(1)-(pos*v[order]).sum(1)/pos.sum(1))
            aucs=np.asarray(aucs)
            if baseline is None: baseline=aucs
            output.append((gen,*key,*np.quantile(aucs,[.025,.975]),*np.quantile(aucs-baseline,[.025,.975]),*np.quantile(gaps,[.025,.975])))
    return pd.DataFrame(output,columns=['generator','reference','mode','auc_lo','auc_hi','delta_lo','delta_hi','gap_lo','gap_hi'])


def main():
    global random_direction
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase1',type=Path,default=Path('outputs/phase1'))
    parser.add_argument('--phase3',type=Path,default=Path('outputs/phase3'))
    parser.add_argument('--output',type=Path,default=Path('outputs/phase4a'))
    parser.add_argument('--shuffle',type=int,default=100)
    parser.add_argument('--bootstrap',type=int,default=2000)
    args=parser.parse_args()
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(42)
    random_direction=rng.normal(size=(23,1024)).astype(np.float32)
    random_direction/=np.linalg.norm(random_direction,axis=1,keepdims=True)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    (out/'complete.json').unlink(missing_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    all_eval=[]; all_decomp=[]
    original=None
    for condition in ('genimage',*CONDITIONS):
        root=args.phase1 if condition=='genimage' else args.phase3
        rows=pd.read_csv(root/'manifest.csv')
        folder=root/'features' if condition=='genimage' else root/'features'/condition
        if len(rows)!=(100000 if condition=='genimage' else 9999):
            raise ValueError(f'Unexpected manifest size: {len(rows)}')
        u=load_updates(folder,len(rows))
        if condition=='genimage':
            train=np.flatnonzero(rows.split.eq('exploration'))
            ids=np.flatnonzero(rows.split.eq('validation'))
            folds=[(0,ids)]
            source=templates(u,rows,train)
            refs={0:source}; origrefs=refs
        else:
            ids=np.arange(len(rows))
            keys=np.array(sorted(rows.image_id.unique()))
            rng_fold=np.random.default_rng(42)
            assignment=dict(zip(rng_fold.permutation(keys),np.arange(len(keys))%5))
            foldid=rows.image_id.map(assignment).to_numpy()
            folds=[(k,np.flatnonzero(foldid==k)) for k in range(5)]
            refs={k:templates(u,rows,np.flatnonzero(foldid!=k)) for k in range(5)}
            if condition=='original':
                original=u
                external_refs=refs
            origrefs=external_refs
        folder=out/condition
        folder.mkdir(exist_ok=True)
        d,c,p=summarize(u,rows,ids,args.bootstrap,rng)
        for name,df in [('decomposition',d),('common_direction',c),('direction_similarity',p)]:
            df.to_csv(folder/f'{name}.csv',index=False)
        lag=d.groupby(['generator','label','lag'])[['same','common','excess']].mean().unstack('label')
        gap=pd.DataFrame({k:lag[k]['fake']-lag[k]['real'] for k in ('same','common','excess')}).reset_index()
        gap['common_fraction']=gap.common/gap.same.replace(0,np.nan)
        gap.to_csv(folder/'lag_gap.csv',index=False)
        all_decomp.append(gap.assign(condition=condition))
        scores=residual_scores(u,rows,folds,refs,source,origrefs,rng)
        scores[['row','fold','reference','mode','adj','late','rank','pc2','pc3']].to_csv(folder/'per_image.csv.gz',index=False,compression='gzip')
        ev=evaluate(scores,rows,args.bootstrap,rng)
        ev.to_csv(folder/'performance.csv',index=False)
        bootstrap_scores(scores,rows,args.bootstrap,rng).to_csv(folder/'bootstrap.csv',index=False)
        scores.merge(rows[['label','generator']],left_on='row',right_index=True).groupby(['reference','mode','label','generator'])[ [c for c in scores if c.startswith(('adj_','eigen_'))] ].mean().to_csv(folder/'depth_spectral.csv')
        all_eval.append(ev.assign(condition=condition))
        sample=np.sort(np.concatenate([rng.choice(g.index,min(256,len(g)),replace=False)
                    for _,g in rows.iloc[ids].groupby(['label','generator'])]))
        cross_image(u,rows,sample,rng,args.shuffle).to_csv(folder/'cross_image.csv',index=False)
        if condition not in ('genimage','original'):
            paired_transform(u,original,rows,ids,rng).groupby(['generator','label','mode']).mean(numeric_only=True).drop(columns='row').to_csv(folder/'transform_identity.csv')
        del scores,u
    perf=pd.concat(all_eval,ignore_index=True)
    gaps=pd.concat(all_decomp,ignore_index=True)
    perf.to_csv(out/'performance.csv',index=False)
    gaps.to_csv(out/'lag_gap.csv',index=False)
    report=out/'report'
    report.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    main_gap=gaps.query("generator=='all' and lag==1").set_index('condition')
    main_gap[['common','excess']].plot.bar(stacked=True)
    plt.ylabel('Fake - Real adjacent inner product')
    plt.tight_layout(); plt.savefig(report/'decomposition.png',dpi=160); plt.close()
    main_perf=perf.query("generator=='all' and metric=='adj'")
    main_perf.pivot(index='condition',columns=['reference','mode'],values='auroc').to_csv(report/'auroc_matrix.csv')
    (report/'Phase4A.html').write_text('<html><meta charset="utf-8"><h1>Phase 4A</h1><img src="decomposition.png"><h2>Lag 1 decomposition</h2>'+main_gap.to_html()+'<h2>Adjacency AUROC</h2>'+main_perf.to_html(index=False)+'</html>',encoding='utf8')
    (out/'complete.json').write_text(json.dumps({'conditions':['genimage',*CONDITIONS],'config':config},indent=2))
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':
    main()
