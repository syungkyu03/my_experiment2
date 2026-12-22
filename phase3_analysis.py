"""Phase 3 geometry and fixed-score evaluation from cached block CLS."""
from pathlib import Path
import html

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

from phase2a import ABLATIONS, core
from phase2b import atomic_csv
from spectral import normalize
from progress import Progress

CONDITIONS = ['original', 'jpeg95', 'jpeg85', 'jpeg70', 'resize256',
              'resize256_jpeg85', 'crop', 'blur1']
REPRESENTATIVE = {'original', 'jpeg85', 'resize256', 'blur1'}
METHODS = ['Global', 'Local', 'B', 'B_drop4', 'C']
N = 23
EDGE = np.arange(N-1)
UPPER = np.triu_indices(N, 1)
PRIMARY = ['angular_rank', 'angular_adj']


def groups(rows, external):
    real = rows.label.eq('real').to_numpy()
    yield 'all', np.flatnonzero(real), np.flatnonzero(~real)
    for gen in sorted(rows.loc[~real, 'generator'].unique()):
        group = rows.generator.eq(gen).to_numpy()
        yield gen, np.flatnonzero(real if external else real & group), np.flatnonzero(~real & group)


def add_scores(data, c1, c2):
    def z(col, cfg):
        return (data[col]-cfg['mean'][col])/cfg['sample_std'][col]
    data['z_rank'], data['z_adj'] = z('angular_rank', c1), z('angular_adj', c1)
    data['Global'], data['Local'] = -data.angular_rank, -data.angular_adj
    data['B'] = -(data.z_rank+data.z_adj)/2
    data['C'] = -(data.z_rank+z('unit_adj', c1))/2
    data['B_drop4'] = -(z('drop_04_rank', c2)+z('drop_04_adj', c2))/2
    return data


def thresholds(c1, c2):
    keys = {'Global': 'minus_angular_rank', 'Local': 'minus_angular_adj', 'B': 'B', 'C': 'C'}
    cuts = {k: c1['exploration_real_thresholds'][v] for k,v in keys.items()}
    cuts['B_drop4'] = c2['exploration_real_thresholds']['drop_04']
    return cuts


def measure(g, unit_adj):
    stats, depth, eigen, vectors = core(g)
    energy = depth['spectrum_energy']
    adj = depth['adjacent']
    entropy = -(energy*np.log(np.maximum(energy, 1e-30))).sum(1)
    singular = np.sqrt(energy)
    singular /= singular.sum(1, keepdims=True)
    random_adj = g[:,UPPER[0],UPPER[1]].mean(1)
    keep = ABLATIONS['drop_04']
    sub = g[:,keep][:,:,keep].astype(np.float64)
    stats.update(unit_adj=unit_adj,
                 drop_04_rank=np.trace(sub,axis1=1,axis2=2)/np.linalg.eigvalsh(sub)[:,-1],
                 drop_04_adj=sub.diagonal(1,axis1=1,axis2=2)[:,np.diff(keep)==1].mean(1),
                 top3=energy[:,:3].sum(1), top5=energy[:,:5].sum(1),
                 spectral_entropy=entropy, energy_effective_rank=np.exp(entropy),
                 singular_effective_rank=np.exp(-(singular*np.log(np.maximum(singular,1e-30))).sum(1)),
                 participation_ratio=1/(energy**2).sum(1),
                 rank90=1+(energy.cumsum(1)<.9).sum(1),
                 positive_adj=np.maximum(adj,0).mean(1), negative_adj=np.minimum(adj,0).mean(1),
                 random_adj=random_adj, excess_adj=adj.mean(1)-random_adj,
                 late_adj=adj[:,-4:].mean(1))
    coords = vectors[:,:,:3]*np.sqrt(eigen[:,None,:3])
    products = coords[:,:-1]*coords[:,1:]
    for k in range(3):
        stats[f'pc{k+1}_adj'] = products[:,:,k].mean(1)
        depth[f'pc{k+1}_adjacent'] = products[:,:,k]
    stats['pc23_adj'] = stats['pc2_adj']+stats['pc3_adj']
    depth['lag_signed'] = np.column_stack([g.diagonal(k,1,2).mean(1) for k in range(1,N)])
    for k in range(N):
        stats[f'eigen_{k+1:02d}'] = energy[:,k]
    for k in range(N-1):
        stats[f'adj_{k+1:02d}'] = adj[:,k]
    return pd.DataFrame(stats), depth


def select_sample(rows, size):
    rng = np.random.default_rng(42)
    return np.sort(np.concatenate([rng.choice(part.index, min(size,len(part)), replace=False)
          for _,part in rows.groupby(['generator','label'])]))


def read_geometry(rows, shards, selected, device):
    grams = np.empty((len(rows),N,N), dtype=np.float32)
    unit = np.empty(len(rows), dtype=np.float32)
    sample = np.empty((len(selected),N,1024), dtype=np.float32)
    slots = np.full(len(rows),-1,dtype=int)
    slots[selected] = np.arange(len(selected))
    seen = np.zeros(len(rows),dtype=bool)
    progress = Progress('Read CLS / Gram',len(rows),'images')
    done = 0
    # Combine small cache shards into bounded batches before sending them to GPU.
    buffer_ids, buffer_cls = [], []
    def consume():
        nonlocal done
        ids = np.concatenate(buffer_ids)
        cls = torch.from_numpy(np.concatenate(buffer_cls)).to(device)
        with torch.inference_mode():
            u = normalize(cls.diff(dim=1))
            unit[ids] = (u[:,:-1]*u[:,1:]).sum(2).mean(1).cpu().numpy()
            u = normalize(normalize(cls).diff(dim=1))
            grams[ids] = (u @ u.transpose(1,2)).cpu().numpy()
            mask = slots[ids]>=0
            sample[slots[ids[mask]]] = u[torch.as_tensor(mask,device=device)].cpu().numpy()
        done += len(ids)
        progress.update(done)
        buffer_ids.clear()
        buffer_cls.clear()
    for idx, cls in shards:
        if (idx.ndim!=1 or idx.dtype.kind not in 'iu' or len(idx)==0 or idx.min()<0
                or idx.max()>=len(rows) or len(np.unique(idx))!=len(idx) or seen[idx].any()
                or cls.shape!=(len(idx),24,1024) or cls.dtype!=np.float32 or not np.isfinite(cls).all()):
            raise ValueError('Invalid or duplicated cache rows')
        seen[idx] = True
        buffer_ids.append(idx)
        buffer_cls.append(cls)
        if sum(map(len,buffer_ids))>=128:
            consume()
    if buffer_ids:
        consume()
    if not seen.all():
        raise ValueError(f'Missing {len(rows)-seen.sum()} CLS rows')
    np.testing.assert_allclose(grams.diagonal(axis1=1,axis2=2),1,atol=2e-5)
    pieces, depths = [], {}
    progress = Progress('Spectral geometry',len(rows),'images')
    for i in range(0,len(rows),256):
        data, depth = measure(grams[i:i+256],unit[i:i+256])
        pieces.append(data)
        for key,value in depth.items():
            if key not in depths:
                depths[key] = np.empty((len(rows),value.shape[1]),dtype=np.float32)
            depths[key][i:i+len(value)] = value
        progress.update(min(i+256,len(rows)))
    return pd.concat(pieces,ignore_index=True), depths, grams, sample


def genimage_cache(source, smoke):
    manifest = pd.read_csv(source/'manifest.csv')
    val = manifest[manifest.split=='validation']
    if len(manifest)!=100000 or len(val)!=60000:
        raise ValueError('Expected original 100k/60k GenImage manifest')
    if smoke:
        val = val.iloc[select_sample(val.reset_index(drop=True),32)]
    lookup = np.full(len(manifest),-1,dtype=int)
    lookup[val.index] = np.arange(len(val))
    def shards():
        for path in sorted((source/'features').glob('*.npz')):
            with np.load(path,allow_pickle=False) as z:
                ids = z['indices']
                if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=len(lookup)):
                    raise ValueError(f'Invalid GenImage cache indices: {path}')
                pos = lookup[ids]
                mask = pos>=0
                if mask.any():
                    yield pos[mask], z['cls'][mask]
    return val.reset_index(drop=True), shards()


def evaluate_scores(data, group_list, cut, condition):
    records = []
    for gen,r,f in group_list:
        y = np.r_[np.zeros(len(r),dtype=int),np.ones(len(f),dtype=int)]
        ids = np.r_[r,f]
        for method in METHODS:
            s = data[method].to_numpy()[ids]
            fpr,tpr,_ = roc_curve(y,s,drop_intermediate=False)
            row = dict(condition=condition,generator=gen,method=method,
                       real_n=len(r),fake_n=len(f),auroc=roc_auc_score(y,s),
                       ap=average_precision_score(y,s),
                       tpr_at_fpr1=tpr[fpr<=.01].max(),tpr_at_fpr5=tpr[fpr<=.05].max(),
                       mean_tpr_0_5=np.sum(np.maximum(0,np.minimum(fpr[1:],.05)-fpr[:-1])*tpr[:-1])/.05)
            for q,k in [('0.95',5),('0.99',1)]:
                flags = s>cut[method][q]
                fp, tp = flags[:len(r)].sum(), flags[len(r):].sum()
                row.update({f'fixed_fpr{k}':fp/len(r),f'fixed_tpr{k}':tp/len(f),
                            f'fp{k}':fp,f'fn{k}':len(f)-tp,
                            f'balanced_accuracy{k}':(1-fp/len(r)+tp/len(f))/2})
            records.append(row)
    return pd.DataFrame(records)


def weighted_auc(real, fake, wr, wf):
    # Shared ID bootstrap weights; ties receive half credit.
    order = np.argsort(real)
    lo = np.searchsorted(real[order],fake,side='left')
    hi = np.searchsorted(real[order],fake,side='right')
    result = []
    for i in range(0,len(wr),128):
        a,b = wr[i:i+128],wf[i:i+128]
        cum = np.pad(np.cumsum(a[:,order],axis=1),((0,0),(1,0)))
        wins = ((cum[:,lo]+cum[:,hi])*.5*b).sum(1)
        result.append(wins/(a.sum(1)*b.sum(1)))
    return np.concatenate(result)


def intervals(rows, data, base, group_list, weights, clusters, condition):
    records, hypothesis, matched, change_ci = [], [], [], []
    progress = Progress(f'{condition} paired bootstrap',len(group_list),'groups')
    aucs, gains = [], []
    for step,(gen,r,f) in enumerate(group_list,1):
        wr,wf = weights[:,clusters[r]],weights[:,clusters[f]]
        cur = {}
        for method in METHODS:
            s = data[method].to_numpy()
            cur[method] = weighted_auc(s[r],s[f],wr,wf)
            b = base[method].to_numpy()
            shift = cur[method]-weighted_auc(b[r],b[f],wr,wf) if condition!='original' else np.zeros(len(wr))
            records.append((condition,gen,method,*np.quantile(cur[method],[.025,.975]),
                            *np.quantile(shift,[.025,.975])))
        gain = cur['B']-np.maximum(cur['Global'],cur['Local'])
        if gen!='all':
            aucs.append(np.column_stack([cur[m] for m in METHODS]))
            gains.append(gain)
        for competitor in ('Global','Local','best_single','B_drop4','C'):
            other = np.maximum(cur['Global'],cur['Local']) if competitor=='best_single' else cur[competitor]
            records.append((condition,gen,'B_minus_'+competitor,
                            *np.quantile(cur['B']-other,[.025,.975]),np.nan,np.nan))
        for metric in PRIMARY+['excess_adj','pc1_energy','adj_negative_rate']:
            s = data[metric].to_numpy()
            x,y = s[r],s[f]
            gap = y.mean()-x.mean()
            boot = (wf@y)/wf.sum(1)-(wr@x)/wr.sum(1)
            pooled = np.sqrt(((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/(len(x)+len(y)-2))
            hypothesis.append(dict(condition=condition,generator=gen,metric=metric,
                real_mean=x.mean(),fake_mean=y.mean(),real_median=np.median(x),fake_median=np.median(y),
                real_sd=x.std(ddof=1),fake_sd=y.std(ddof=1),gap=gap,cohen_d=gap/pooled if pooled else np.nan,
                lo95=np.quantile(boot,.025),hi95=np.quantile(boot,.975),
                lower_is_fake_auc=roc_auc_score(np.r_[np.zeros(len(x)),np.ones(len(y))],-np.r_[x,y]),
                expected_direction='higher' if metric in ('pc1_energy','adj_negative_rate') else 'lower',
                direction_matches=gap>0 if metric in ('pc1_energy','adj_negative_rate') else gap<0))
        if condition!='original':
            for metric in PRIMARY+METHODS:
                d = (data[metric]-base[metric]).to_numpy()
                dr = (wr@d[r])/wr.sum(1)
                df = (wf@d[f])/wf.sum(1)
                change_ci.append((condition,gen,metric,*np.quantile(dr,[.025,.975]),
                                  *np.quantile(df,[.025,.975]),*np.quantile(df-dr,[.025,.975])))
        rid = pd.Series(r,index=rows.image_id.iloc[r])
        fi = f[rows.image_id.iloc[f].isin(rid.index).to_numpy()]
        ri = rid.loc[rows.image_id.iloc[fi].to_numpy()].to_numpy()
        # Multiple generated images can share a single Real ID. Aggregate pairs
        # by that ID before resampling to avoid duplicating the bootstrap matrix.
        pair_clusters, inverse = np.unique(clusters[ri],return_inverse=True)
        w = weights[:,pair_clusters]
        counts = np.bincount(inverse)
        denominator = w@counts
        for method in PRIMARY+['B']:
            d = data[method].to_numpy()[fi]-data[method].to_numpy()[ri]
            win = d>0 if method=='B' else d<0
            gap_draws = (w@np.bincount(inverse,weights=d))/denominator
            win_draws = (w@np.bincount(inverse,weights=win.astype(float)))/denominator
            matched.append(dict(condition=condition,generator=gen,metric=method,n=len(d),
                matched_id_count=len(pair_clusters),gap=d.mean(),expected_direction_fraction=win.mean(),
                gap_lo95=np.quantile(gap_draws,.025),gap_hi95=np.quantile(gap_draws,.975),
                fraction_lo95=np.quantile(win_draws,.025),fraction_hi95=np.quantile(win_draws,.975)))
        progress.update(step)
    macro = np.mean(aucs,axis=0)
    worst = np.min(aucs,axis=0)
    for name, arr in [('macro',macro),('worst',worst)]:
        for j,m in enumerate(METHODS):
            records.append((condition,name,m,*np.quantile(arr[:,j],[.025,.975]),np.nan,np.nan))
    records.append((condition,'macro','B_minus_best_single',
                    *np.quantile(np.mean(gains,axis=0),[.025,.975]),np.nan,np.nan))
    return (pd.DataFrame(records,columns=['condition','generator','metric','lo95','hi95','change_lo95','change_hi95']),
            pd.DataFrame(hypothesis),pd.DataFrame(matched),
            pd.DataFrame(change_ci,columns=['condition','generator','metric','real_lo95','real_hi95',
                         'fake_lo95','fake_hi95','gap_lo95','gap_hi95']))


def auc_pair(score,r,f):
    return roc_auc_score(np.r_[np.zeros(len(r)),np.ones(len(f))],score[np.r_[r,f]])


def structure(rows, data, depth, grams, group_list, condition, dataset):
    scalars = [k for k in data if k not in METHODS and not k.startswith(('eigen_','adj_0','adj_1','adj_2'))]
    arrays = dict(depth)
    arrays['gram'] = grams.reshape(len(rows),-1)
    records, scalar = [], []
    for gen,r,f in group_list:
        for name,value in arrays.items():
            a,b = value[r].mean(0),value[f].mean(0)
            for j,(x,y) in enumerate(zip(a,b)):
                records.append((dataset,condition,gen,name,j+1,x,y,y-x))
        for name in scalars:
            a,b = data[name].to_numpy()[r],data[name].to_numpy()[f]
            scalar.append((dataset,condition,gen,name,np.nanmean(a),np.nanmean(b),
                           np.nanmean(b)-np.nanmean(a),np.isfinite(a).sum(),np.isfinite(b).sum()))
    return (pd.DataFrame(records,columns=['dataset','condition','generator','metric','position','real_mean','fake_mean','gap']),
            pd.DataFrame(scalar,columns=['dataset','condition','generator','metric','real_mean','fake_mean','gap','real_n','fake_n']))


def complementarity(rows,data,group_list,cut,edges,condition,dataset,full):
    cov, conditional, errors = [], [], []
    z = data[['z_rank','z_adj']].to_numpy()
    for gen,r,f in group_list:
        for label,ids in [('real',r),('fake',f)]:
            x,y = z[ids].T
            v = np.cov(x,y,ddof=1)
            cov.append((dataset,condition,gen,label,len(ids),np.corrcoef(x,y)[0,1],
                        spearmanr(x,y).statistic,v[0,1],v[0,0],v[1,1],v[0,1]*.5,
                        v.trace()/4,(v.trace()+2*v[0,1])/4))
        if not full:
            continue
        for keep,other in [('angular_rank','Local'),('angular_adj','Global')]:
            bins = np.searchsorted(edges[keep][1:-1],data[keep].to_numpy(),side='right')
            for k in range(len(edges[keep])-1):
                rr,ff = r[bins[r]==k],f[bins[f]==k]
                auc = auc_pair(data[other].to_numpy(),rr,ff) if min(len(rr),len(ff))>=10 else np.nan
                conditional.append((dataset,condition,gen,keep,k+1,edges[keep][k],edges[keep][k+1],
                                    len(rr),len(ff),other,auc))
        for target,q in [(1,'0.99'),(5,'0.95')]:
            ids = np.r_[r,f]
            y = np.r_[np.zeros(len(r),dtype=bool),np.ones(len(f),dtype=bool)]
            for policy in ('fixed','matched_fpr'):
                ok = []
                for method in ('Global','Local','B'):
                    s = data[method].to_numpy()
                    if policy=='fixed':
                        detected = s[ids]>cut[method][q]
                    else:
                        fp,tp,t = roc_curve(y,s[ids],drop_intermediate=False)
                        best = np.flatnonzero(fp<=target/100)
                        detected = s[ids]>=t[best[np.argmax(tp[best])]]
                    ok.append(detected==y)
                a,b,c = ok
                for label,mask in [('real',~y),('fake',y)]:
                    errors.append((dataset,condition,gen,label,policy,target,mask.sum(),
                                   (mask&a&~b).sum(),(mask&~a&b).sum(),(mask&a&b).sum(),
                                   (mask&~a&~b).sum(),(mask&c&~a).sum(),(mask&c&~b).sum(),
                                   (mask&~c&a).sum(),(mask&~c&b).sum(),(mask&c&~a&~b).sum(),
                                   (mask&~c&a&b).sum()))
    return (pd.DataFrame(cov,columns=['dataset','condition','generator','label','n','pearson','spearman',
             'covariance','var_rank','var_adj','covariance_contribution','variance_without_covariance','var_B']),
            pd.DataFrame(conditional,columns=['dataset','condition','generator','conditioning_metric','bin','lower','upper','real_n','fake_n','evaluated_method','auroc']),
            pd.DataFrame(errors,columns=['dataset','condition','generator','label','policy','target_fpr_percent','n',
            'global_only_correct','local_only_correct','both_correct','both_wrong','B_correct_global_wrong',
            'B_correct_local_wrong','B_wrong_global_correct','B_wrong_local_correct','B_rescues_both_wrong','B_loses_both_correct']))


def permutation(rng,n,mode):
    if mode=='random':
        return rng.random((n,N)).argsort(1)
    if mode=='reverse':
        return np.broadcast_to(np.arange(N-1,-1,-1),(n,N))
    if mode.startswith('local'):
        width = int(mode[-1])
        return np.concatenate([start+rng.random((n,min(width,N-start))).argsort(1)
                               for start in range(0,N,width)],axis=1)
    # Permute contiguous four-update blocks while retaining their internal order.
    blocks = [np.arange(i,min(i+4,N)) for i in range(0,N,4)]
    return np.array([np.concatenate([blocks[j] for j in order])
                     for order in rng.random((n,len(blocks))).argsort(1)])


def shuffle_analysis(rows,data,grams,selected,updates,c1,repeats,device,external,condition,dataset):
    rng = np.random.default_rng(42)
    subset = rows.iloc[selected].reset_index(drop=True)
    g = grams[selected]
    r0 = data.angular_rank.to_numpy()[selected]
    a0 = data.angular_adj.to_numpy()[selected]
    sample_groups = list(groups(subset,external))
    strata = [part.index.to_numpy() for _,part in subset.groupby(['generator','label'])]
    dense = torch.from_numpy(updates).to(device)
    def combine(r,a):
        return -((r-c1['mean']['angular_rank'])/c1['sample_std']['angular_rank']
                 +(a-c1['mean']['angular_adj'])/c1['sample_std']['angular_adj'])/2
    def record(mode,repeat,r,a):
        scores = combine(r,a)
        for gen,rr,ff in sample_groups:
            records.append((dataset,condition,gen,mode,repeat,
               r[ff].mean()-r[rr].mean(),a[ff].mean()-a[rr].mean(),
               auc_pair(-r,rr,ff),auc_pair(-a,rr,ff),auc_pair(scores,rr,ff)))
    records = []
    record('original',0,r0,a0)
    modes = ('reverse','local2','local4','local8','group','random')
    progress = Progress(f'{dataset}/{condition} order and cross-image nulls',repeats,'repeats')
    for rep in range(repeats):
        for mode in modes:
            if mode=='reverse' and rep:
                continue
            p = permutation(rng,len(g),mode)
            adj = g[np.arange(len(g))[:,None],p[:,:-1],p[:,1:]].mean(1)
            if mode=='reverse':
                np.testing.assert_allclose(adj,a0,atol=1e-7)
            # PGP^T preserves eigenvalues, including the spectral radius.
            if rep==0:
                shuffled = g[np.arange(len(g))[:,None,None],p[:,:,None],p[:,None,:]]
                rank = np.trace(shuffled,axis1=1,axis2=2)/np.linalg.eigvalsh(shuffled)[:,-1]
                np.testing.assert_allclose(rank,r0,atol=2e-5)
            record(mode,rep,r0,adj)
        cross = np.empty_like(g)
        for ids in strata:
            if len(ids)<N:
                raise ValueError('Cross-image control requires at least 23 images per stratum')
            shuffled = rng.permutation(ids)
            shifts = rng.choice(len(ids),N,replace=False)
            source = shuffled[(np.arange(len(ids))[:,None]+shifts)%len(ids)]
            for start in range(0,len(ids),128):
                src = torch.as_tensor(source[start:start+128],device=device)
                u = dense[src,torch.arange(N,device=device)]
                cross[ids[start:start+128]] = (u @ u.transpose(1,2)).cpu().numpy()
        ranks = np.trace(cross,axis1=1,axis2=2)/np.linalg.eigvalsh(cross)[:,-1]
        record('cross_image',rep,ranks,cross.diagonal(1,1,2).mean(1))
        p = permutation(rng,len(cross),'random')
        record('cross_image_random',rep,ranks,cross[np.arange(len(cross))[:,None],p[:,:-1],p[:,1:]].mean(1))
        progress.update(rep+1)
    # Scalar null uses full data; one shared permutation of the Real stratum.
    all_groups = list(groups(rows,external))
    strata = [part.index.to_numpy() for _,part in rows.groupby(['generator','label'])]
    rank,adj = data.angular_rank.to_numpy(),data.angular_adj.to_numpy()
    progress = Progress(f'{dataset}/{condition} scalar shuffle',repeats+1,'repeats')
    for rep in range(repeats+1):
        a = adj.copy()
        if rep:
            for ids in strata:
                a[ids] = rng.permutation(a[ids])
        scores = combine(rank,a)
        for gen,r,f in all_groups:
            records.append((dataset,condition,gen,'scalar_shuffle' if rep else 'scalar_original',
              rep,rank[f].mean()-rank[r].mean(),a[f].mean()-a[r].mean(),
              auc_pair(-rank,r,f),auc_pair(-a,r,f),auc_pair(scores,r,f)))
        progress.update(rep+1)
    return pd.DataFrame(records,columns=['dataset','condition','generator','mode','repeat',
                                       'rank_gap','adj_gap','global_auc','local_auc','B_auc'])


def save(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_csv(frame,path)


def plot_results(out, performance, shifts, cross, structures, scalar, cov, shuffle, data, rows, gen_data, gen_rows):
    figdir = out/'report'/'figures'
    figdir.mkdir(parents=True,exist_ok=True)
    def finish(name):
        plt.tight_layout()
        plt.savefig(figdir/name,dpi=150)
        plt.close()
    def heat(grid,title,name,vmin=None,vmax=None):
        fig,ax = plt.subplots(figsize=(max(7,len(grid.columns)*1.15),max(4,len(grid)*.48)))
        im = ax.imshow(grid,cmap='viridis',aspect='auto',vmin=vmin,vmax=vmax)
        ax.set_xticks(np.arange(len(grid.columns)),grid.columns,rotation=35,ha='right')
        ax.set_yticks(np.arange(len(grid)),grid.index)
        ax.set_title(title)
        for (i,j),x in np.ndenumerate(grid.to_numpy()):
            ax.text(j,i,f'{x:.3f}',ha='center',va='center',fontsize=8,color='white' if x<.75 else 'black')
        fig.colorbar(im,ax=ax)
        finish(name)
    original = performance[(performance.condition=='original')&(performance.generator!='all')]
    heat(original.pivot(index='generator',columns='method',values='auroc')[METHODS],
         'Original AUROC', 'generator_auc.png',0,1)
    perf = performance[performance.method=='B'].pivot(index='generator',columns='condition',values='auroc')
    heat(perf[CONDITIONS],'Method B robustness','robustness.png',0,1)
    grid = cross[(cross.generator=='all')&(cross.method=='B')].pivot(index='real_condition',columns='fake_condition',values='auroc')
    heat(grid.loc[CONDITIONS,CONDITIONS],'Real / Fake processing AUROC','cross_condition.png',0,1)
    for metric,name,title in [('spectrum_energy','spectrum.png','Normalized eigenvalues'),
                              ('adjacent','adjacency.png','Adjacent cosine by depth'),
                              ('lag_signed','lag.png','Average cosine by lag')]:
        fig,axes = plt.subplots(1,2,figsize=(11,4),sharey=True)
        for ax,dataset in zip(axes,['GenImage','Synthbuster']):
            f = structures[(structures.dataset==dataset)&(structures.condition=='original')&
                           (structures.generator=='all')&(structures.metric==metric)]
            for label in ('real','fake'):
                ax.plot(f.position,f[label+'_mean'],marker='.',label=label)
            ax.set(title=dataset,xlabel='Position',ylabel=title)
            ax.legend()
        finish(name)
    fig,axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,dataset in zip(axes,['GenImage','Synthbuster']):
        f = structures[(structures.dataset==dataset)&(structures.condition=='original')&
                       (structures.generator=='all')&(structures.metric=='spectrum_energy')]
        for label in ('real','fake'):
            ax.plot(f.position,f[label+'_mean'].cumsum(),marker='.',label=label)
        ax.set(title=dataset,xlabel='Number of axes',ylabel='Cumulative energy')
        ax.legend()
    finish('cumulative_spectrum.png')
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,dataset in zip(axes,['GenImage','Synthbuster']):
        v = structures[(structures.dataset==dataset)&(structures.condition=='original')&
                       (structures.generator=='all')&(structures.metric=='gram')].gap.to_numpy().reshape(N,N)
        lim = np.max(np.abs(v))
        im = ax.imshow(v,cmap='coolwarm',vmin=-lim,vmax=lim)
        ax.set_title(dataset+' Fake - Real')
        fig.colorbar(im,ax=ax)
    finish('gram_difference.png')
    fig,axes = plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
    from matplotlib.patches import Ellipse
    for ax,dataset,frame,meta in zip(axes,['GenImage','Synthbuster'],[gen_data,data],[gen_rows,rows]):
        rng = np.random.default_rng(42)
        for label,color in [('real','tab:blue'),('fake','tab:orange')]:
            x = frame.loc[meta.label==label,['z_rank','z_adj']].to_numpy()
            draw = x[rng.choice(len(x),min(3500,len(x)),replace=False)]
            ax.scatter(*draw.T,s=4,alpha=.14,color=color,label=label)
            ev,vec = np.linalg.eigh(np.cov(x.T))
            angle = np.degrees(np.arctan2(vec[1,-1],vec[0,-1]))
            ax.add_patch(Ellipse(x.mean(0),4*np.sqrt(max(ev[-1],0)),4*np.sqrt(max(ev[0],0)),
                                angle=angle,fill=False,color=color,lw=1.4))
            ax.scatter(*x.mean(0),color=color,marker='x')
        ax.set(title=dataset,xlabel='Stable Rank (source Z)',ylabel='Adjacent cosine (source Z)')
        ax.legend()
    for ax in axes:
        x = np.array(ax.get_xlim())
        for cut in (data.attrs['B_threshold5'],data.attrs['B_threshold1']):
            ax.plot(x,-2*cut-x,'k--',lw=.8)
    finish('global_local.png')
    agg = shuffle[(shuffle.generator=='all')&(shuffle.condition=='original')&
                  (~shuffle['mode'].str.startswith('scalar'))].groupby(['dataset','mode']).B_auc.mean().unstack(0)
    agg.plot.bar(figsize=(10,4),rot=35);plt.ylabel('AUROC');finish('order_sensitivity.png')
    q = shifts[(shifts.generator=='all')&(shifts.metric=='B')].set_index('condition').loc[CONDITIONS]
    q[['real_change','fake_change']].plot.bar(figsize=(10,4),rot=35);plt.ylabel('Score change');finish('score_shift.png')
    c = cov[(cov.generator=='all')&(cov.condition=='original')].copy()
    c['group'] = c.dataset+' / '+c.label
    c.set_index('group')[['variance_without_covariance','var_B']].plot.bar(figsize=(8,4),rot=20)
    plt.ylabel('Variance');finish('covariance.png')


def evaluate_phase3(rows,cache,source,out,c1,c2,repeats,shuffle_repeats,device,smoke):
    cut = thresholds(c1,c2)
    ext_groups = list(groups(rows,True))
    keys, clusters = np.unique(rows.image_id,return_inverse=True)
    weights = np.random.default_rng(42).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=repeats).astype(np.float32)
    # All nine Fake images and their common Real share one bootstrap cluster.
    selected = select_sample(rows,256)
    scores, cis, hypotheses, matched, matched_perf, shift_cis = [], [], [], [], [], []
    structure_tables, scalar_tables, cov_tables, conditional_tables, error_tables, null_tables = [],[],[],[],[],[]
    per_condition, shift_rows = {}, []
    real_ids = set(rows.loc[rows.label=='real','image_id'])
    matched_mask = rows.image_id.isin(real_ids).to_numpy()
    paired_groups = [(g,r,f[matched_mask[f]]) for g,r,f in ext_groups]
    for condition in CONDITIONS:
        print(f'[5/8] External analysis / {condition}',flush=True)
        # Cross-image control needs sampled updates only for the representative conditions.
        sample_ids = selected if condition in REPRESENTATIVE else np.array([],dtype=int)
        data, depth, gram, updates = read_geometry(rows,cache(condition),sample_ids,device)
        data = add_scores(data,c1,c2)
        if not np.isfinite(data.drop(columns=['pc1_flip_rate_strong']).to_numpy()).all():
            raise ValueError('Nonfinite external metrics')
        if condition=='original':
            base = data
            edges = {key:np.r_[-np.inf,np.unique(data[key].quantile(np.arange(1,10)/10)),np.inf]
                     for key in PRIMARY}
        per_condition[condition] = data
        scored = evaluate_scores(data,ext_groups,cut,condition)
        scores.append(scored)
        matched_perf.append(evaluate_scores(data,paired_groups,cut,condition))
        ci,hyp,paired,shift_ci = intervals(rows,data,base,ext_groups,weights,clusters,condition)
        shift_cis.append(shift_ci)
        cis.append(ci);hypotheses.append(hyp);matched.append(paired)
        st,sc = structure(rows,data,depth,gram,ext_groups,condition,'Synthbuster')
        structure_tables.append(st);scalar_tables.append(sc)
        cv,cn,er = complementarity(rows,data,ext_groups,cut,edges,condition,'Synthbuster',condition in REPRESENTATIVE)
        cov_tables.append(cv);conditional_tables.append(cn);error_tables.append(er)
        if condition in REPRESENTATIVE:
            null_tables.append(shuffle_analysis(rows,data,gram,sample_ids,updates,c1,shuffle_repeats,
                                               device,True,condition,'Synthbuster'))
        image_table = pd.concat([rows[['image_id','label','generator']],data],axis=1)
        save(image_table,out/'per_image'/f'{condition}.csv.gz')
        delta = data-base
        for gen,r,f in ext_groups:
            for metric in PRIMARY+METHODS:
                d = delta[metric].to_numpy()
                shift_rows.append((condition,gen,metric,d[r].mean(),d[f].mean(),d[f].mean()-d[r].mean()))
        del gram,depth,updates
    print('[6/8] Robustness and cross-condition evaluation',flush=True)
    performance = pd.concat(scores,ignore_index=True)
    intervals_table = pd.concat(cis,ignore_index=True)
    hypothesis_table = pd.concat(hypotheses,ignore_index=True)
    original = performance[performance.condition=='original']
    paired_perf = pd.concat(matched_perf,ignore_index=True)
    macro = performance[performance.generator!='all'].groupby(['condition','method']).auroc.agg(macro='mean',worst='min').reset_index()
    fusion = performance.pivot(index=['condition','generator'],columns='method',values='auroc').reset_index()
    fusion['fusion_gain'] = fusion.B-fusion[['Global','Local']].max(axis=1)
    fusion['B_minus_Global'] = fusion.B-fusion.Global
    fusion['B_minus_Local'] = fusion.B-fusion.Local
    fusion['B_minus_B_drop4'] = fusion.B-fusion.B_drop4
    save(original,out/'phase3a'/'performance.csv')
    save(fusion[fusion.condition=='original'],out/'phase3a'/'by_generator.csv')
    cohorts = {'glide':'overlapping_names','stable-diffusion-1-4':'overlapping_names',
               'stable-diffusion-1-3':'related_family','stable-diffusion-2':'related_family',
               'stable-diffusion-xl':'related_family','midjourney-v5':'related_family',
               'dalle2':'new_generator_names','dalle3':'new_generator_names','firefly':'new_generator_names'}
    cohort = original.assign(cohort=original.generator.map(cohorts)).dropna(subset=['cohort'])
    if not cohort.empty:
        save(cohort.groupby(['cohort','method']).auroc.agg(macro='mean',worst='min',generators='size').reset_index(),
             out/'phase3a'/'generator_cohorts.csv')
    save(macro[macro.condition=='original'],out/'phase3a'/'macro_worst.csv')
    save(intervals_table[intervals_table.condition=='original'],out/'phase3a'/'bootstrap.csv')
    save(hypothesis_table[hypothesis_table.condition=='original'],out/'phase3a'/'hypothesis.csv')
    save(pd.concat(matched,ignore_index=True),out/'phase3a'/'matched_id.csv')
    save(paired_perf,out/'phase3a'/'matched_id_performance.csv')
    save(original[['generator','method','fixed_fpr1','fixed_tpr1','fp1','fn1','balanced_accuracy1',
                   'fixed_fpr5','fixed_tpr5','fp5','fn5','balanced_accuracy5']],out/'phase3a'/'fixed_threshold.csv')
    b = original.set_index(['generator','method']).auroc
    performance['delta_original'] = performance.auroc-performance.set_index(['generator','method']).index.map(b)
    save(performance,out/'phase3b'/'robustness.csv')
    save(macro,out/'phase3b'/'macro_worst.csv')
    save(fusion,out/'phase3b'/'fusion_gain.csv')
    save(intervals_table,out/'phase3b'/'bootstrap.csv')
    save(hypothesis_table,out/'phase3b'/'hypothesis.csv')
    shifts = pd.DataFrame(shift_rows,columns=['condition','generator','metric','real_change','fake_change','gap_change'])
    shifts = shifts.merge(pd.concat(shift_cis,ignore_index=True),on=['condition','generator','metric'],how='left')
    save(shifts,out/'phase3b'/'score_shift.csv')
    cross_rows = []
    for gen,r,f in ext_groups:
        y = np.r_[np.zeros(len(r)),np.ones(len(f))]
        for rc in CONDITIONS:
            for fc in CONDITIONS:
                for method in ('Global','Local','B'):
                    s = np.r_[per_condition[rc][method].to_numpy()[r],per_condition[fc][method].to_numpy()[f]]
                    cross_rows.append((gen,rc,fc,method,roc_auc_score(y,s)))
    cross = pd.DataFrame(cross_rows,columns=['generator','real_condition','fake_condition','method','auroc'])
    save(cross,out/'phase3b'/'cross_condition.csv')
    old = pd.read_csv(source.parent/'phase2b'/'scores.csv')
    old = old[(old.split=='validation')&(old.generator=='all')&old.condition.isin(CONDITIONS)]
    old = old.assign(method=old.score.replace({'rank':'Global','adj':'Local'}))
    compare = performance[performance.generator=='all'].merge(old[['condition','method','auroc']],on=['condition','method'],suffixes=('_synthbuster','_genimage'))
    compare['domain_gap'] = compare.auroc_synthbuster-compare.auroc_genimage
    save(compare,out/'phase3b'/'genimage_comparison.csv')
    print('[7/8] GenImage cached geometry and integrated Phase 3C',flush=True)
    gen_rows, shards = genimage_cache(source,smoke)
    sel = select_sample(gen_rows,256)
    # Record the exact sampled rows for replay of the order and cross-image controls.
    samples = []
    for dataset,meta,indices in [('Synthbuster',rows,selected),('GenImage',gen_rows,sel)]:
        sample = meta.iloc[indices][['path','label','generator']].copy() if 'path' in meta else meta.iloc[indices][['label','generator']].copy()
        sample.insert(0,'row',indices)
        sample.insert(0,'dataset',dataset)
        samples.append(sample)
    save(pd.concat(samples,ignore_index=True),out/'phase3c'/'shuffle_sample.csv')
    gen_data, depth, gram, updates = read_geometry(gen_rows,shards,sel,device)
    gen_data = add_scores(gen_data,c1,c2)
    gen_groups = list(groups(gen_rows,False))
    st,sc = structure(gen_rows,gen_data,depth,gram,gen_groups,'original','GenImage')
    structure_tables.append(st);scalar_tables.append(sc)
    edges = {key:np.r_[-np.inf,np.unique(gen_data[key].quantile(np.arange(1,10)/10)),np.inf] for key in PRIMARY}
    cv,cn,er = complementarity(gen_rows,gen_data,gen_groups,cut,edges,'original','GenImage',True)
    cov_tables.append(cv);conditional_tables.append(cn);error_tables.append(er)
    null_tables.append(shuffle_analysis(gen_rows,gen_data,gram,sel,updates,c1,shuffle_repeats,
                                        device,False,'original','GenImage'))
    del gram,depth,updates
    save(pd.concat([gen_rows[['label','generator']],gen_data],axis=1),out/'per_image'/'genimage_validation.csv.gz')
    gen_performance = evaluate_scores(gen_data,gen_groups,cut,'original')
    save(gen_performance,out/'phase3c'/'genimage_performance.csv')
    if not smoke:
        actual = gen_performance.loc[(gen_performance.generator=='all')&(gen_performance.method=='B'),'auroc'].iloc[0]
        expected = c2['baseline_B_validation_auc']
        print(f'GenImage B reproduction: {actual:.8f} (Phase 2A {expected:.8f})',flush=True)
        save(pd.DataFrame([dict(recomputed_B_auc=actual,reference_B_auc=expected,delta=actual-expected)]),
             out/'phase3c'/'genimage_reproduction.csv')
    structures = pd.concat(structure_tables,ignore_index=True)
    scalar = pd.concat(scalar_tables,ignore_index=True)
    cov = pd.concat(cov_tables,ignore_index=True)
    null = pd.concat(null_tables,ignore_index=True)
    summary = null.groupby(['dataset','condition','generator','mode']).agg(
              repeats=('repeat','size'),rank_gap=('rank_gap','mean'),adj_gap=('adj_gap','mean'),
              global_auc=('global_auc','mean'),local_auc=('local_auc','mean'),B_auc=('B_auc','mean'),
              B_auc_lo=('B_auc',lambda s:s.quantile(.025)),B_auc_hi=('B_auc',lambda s:s.quantile(.975))).reset_index()
    cdir = out/'phase3c'
    save(structures[structures.metric=='spectrum_energy'],cdir/'spectrum'/'energy.csv')
    save(scalar,cdir/'scalar_summary.csv')
    contrib = scalar[scalar.metric.isin(['angular_adj','pc1_adj','pc2_adj','pc3_adj','pc23_adj','late_adj'])].pivot(
        index=['dataset','condition','generator'],columns='metric',values='gap').reset_index()
    contrib['pc4_to_23_gap'] = contrib.angular_adj-contrib.pc1_adj-contrib.pc23_adj
    contribution_denom = contrib.angular_adj.replace(0,np.nan)
    contrib['pc23_net_gap_fraction'] = contrib.pc23_adj/contribution_denom
    contrib['last_four_net_gap_fraction'] = 4*contrib.late_adj/(22*contribution_denom)
    save(contrib,cdir/'local_dynamics'/'gap_decomposition.csv')
    save(structures[structures.metric!='spectrum_energy'],cdir/'local_dynamics'/'structure.csv')
    save(scalar[scalar.metric.isin(['angular_adj','random_adj','excess_adj'])],cdir/'excess_adjacency'/'summary.csv')
    # Fixed raw sign for order-specific Adj statistics.
    excess = []
    for dataset,meta,frames,external in [('Synthbuster',rows,per_condition,True),
                                         ('GenImage',gen_rows,{'original':gen_data},False)]:
        for condition,frame in frames.items():
            for gen,r,f in groups(meta,external):
                for key in ('angular_adj','random_adj','excess_adj'):
                    excess.append((dataset,condition,gen,key,auc_pair(-frame[key].to_numpy(),r,f)))
    save(pd.DataFrame(excess,columns=['dataset','condition','generator','metric','lower_is_fake_auc']),
         cdir/'excess_adjacency'/'auroc.csv')
    save(cov,cdir/'complementarity'/'covariance.csv')
    save(pd.concat(conditional_tables),cdir/'complementarity'/'conditional.csv')
    save(pd.concat(error_tables),cdir/'complementarity'/'errors.csv')
    for folder,mask in [('order_sensitivity',~summary['mode'].str.startswith(('scalar','cross'))),
                        ('cross_image',summary['mode'].isin(['original','random','cross_image','cross_image_random'])),
                        ('complementarity',summary['mode'].str.startswith('scalar'))]:
        save(summary[mask],cdir/folder/'shuffle_summary.csv')
    save(null,cdir/'shuffle_repeats.csv.gz')
    print('[8/8] Report and figures',flush=True)
    base.attrs['B_threshold5'] = cut['B']['0.95']
    base.attrs['B_threshold1'] = cut['B']['0.99']
    plot_results(out,performance,shifts,cross,structures,scalar,cov,null,base,rows,gen_data,gen_rows)
    report = out/'report'
    ptable = fusion[fusion.condition=='original'][['generator',*METHODS,'fusion_gain']]
    htable = hypothesis_table[(hypothesis_table.condition=='original')&hypothesis_table.metric.isin(PRIMARY)]
    rtable = performance[(performance.generator=='all')&(performance.method=='B')][
             ['condition','auroc','delta_original','fixed_fpr5','fixed_tpr5','tpr_at_fpr5']]
    ntable = summary[(summary.generator=='all')&(summary.condition=='original')]
    ctable = cov[(cov.generator=='all')&(cov.condition=='original')]
    intro = (f'{len(rows):,} external images ({sum(rows.label=="real")} Real), '
             f'{len(gen_rows):,} cached GenImage validation images. Fixed GenImage calibration. '
             'Matched-ID analysis excludes the missing Real ID and corresponding Fake images. '
             'Real PNG source verified by ID and integrity; pixel equality with TIFF remains unverified. '
             'Cross-image null uses class and generator labels. Bootstrap intervals cluster by RAISE ID. '
             'Shuffle quantiles describe null repetitions. Order and cross-image controls sample up to 256 images per original generator/label stratum. All external results are evaluation-only.')
    sections = [('Original AUROC',ptable),('Hypothesis',htable),('Robustness',rtable),
                ('Original covariance',ctable),('Original shuffles',ntable)]
    md = ['# Phase 3 — External generalization and geometry','',intro,'']
    page = ['<!doctype html><html><meta charset="utf-8"><title>Phase 3</title><style>body{font:15px system-ui;margin:32px;color:#222}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border:1px solid #ddd}img{max-width:100%;height:auto}h2{margin-top:32px}</style>',
            '<h1>Phase 3 — External generalization and geometry</h1>',f'<p>{html.escape(intro)}</p>']
    for name,table in sections:
        md += ['## '+name,'','```text',table.round(5).to_string(index=False),'```','']
        page += [f'<h2>{html.escape(name)}</h2>',table.round(5).to_html(index=False)]
    for p in sorted((report/'figures').glob('*.png')):
        md += [f'![{p.stem}](figures/{p.name})','']
        page += [f'<h2>{html.escape(p.stem)}</h2><img src="figures/{html.escape(p.name)}">']
    (report/'Phase3.md').write_text('\n'.join(md),encoding='utf-8')
    (report/'Phase3.html').write_text('\n'.join(page)+ '</html>',encoding='utf-8')
