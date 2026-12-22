"""Training-free combinations and paired diagnostics from Phase 2B exports."""
import argparse
import itertools
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

from progress import Progress


BASELINES = ['A', 'B', 'C', 'D', 'B_drop4']
FEATURES = {
    'pc1': ('pc1_energy', 1),
    'pc2': ('pc2_adj', -1),
    'pc3': ('pc3_adj', -1),
    'late': ('late_adj', -1),
    'late_pc2': ('late_pc2_adj', -1),
    'adj': ('angular_adj', -1),
    'rank': ('angular_rank', -1),
    'drop4_adj': ('drop_04_adj', -1),
    'drop4_rank': ('drop_04_rank', -1),
    'loo': ('loo_pc1_energy', 1),
    'pc23': ('pc23_adj', -1),
}
COMBINATIONS = {
    'E': ['pc1', 'pc2'],
    'F': ['pc1', 'late'],
    'G': ['pc1', 'pc2', 'late'],
    'H': ['pc1', 'pc2', 'pc3'],
    'I': ['pc1', 'late_pc2'],
    'J': ['pc1', 'pc2', 'late', 'adj'],
    'K': ['loo', 'pc2', 'late'],
    'G_minus_pc1': ['pc2', 'late'],
    'H_minus_pc2': ['pc1', 'pc3'],
}
RESPONSES = {'R1': ['jpeg50'], 'R2': ['resize64'], 'R3': ['blur2'],
             'R4': ['jpeg50', 'resize64'], 'R5': ['jpeg50', 'resize64', 'blur2']}
WEIGHT_PAIRS = {
    'B': ['rank', 'adj'], 'B_drop4': ['drop4_rank', 'drop4_adj'],
    'E': ['pc1', 'pc2'], 'F': ['pc1', 'late'],
}


def save(frame, out, filename):
    frame.to_csv(out/filename, index=False, encoding='utf-8-sig')


def groups(manifest):
    for split, part in manifest.groupby('split'):
        yield split, 'all', part.index.to_numpy()
        for generator, sub in part.groupby('generator'):
            yield split, generator, sub.index.to_numpy()


def auc(real, fake):
    scores = np.concatenate([real, fake], axis=0)
    ranks = rankdata(scores, axis=0)
    nr, nf = len(real), len(fake)
    return (ranks[nr:].sum(axis=0)-nf*(nf+1)/2)/(nr*nf)


def normalization(values, explore):
    mean = values.loc[explore].mean()
    std = values.loc[explore].std(ddof=1)
    assert (std > 0).all(), 'Constant exploration feature'
    return mean, std


def fixed_thresholds(scores, real_explore):
    return scores.loc[real_explore].quantile([.95, .99], interpolation='higher')


def operating(pos, values, cuts):
    fpr, tpr, _ = roc_curve(pos, values, drop_intermediate=False)
    # Trapezoids are also correct for tied scores, where the ROC has a sloped segment.
    upper = np.minimum(fpr[1:], .05)
    dx = fpr[1:] - fpr[:-1]
    width = np.clip(upper-fpr[:-1], 0, None)
    slope = np.divide(tpr[1:]-tpr[:-1], dx, out=np.zeros_like(dx), where=dx>0)
    area = (width*tpr[:-1]+.5*slope*width**2).sum()/.05
    flags = values[:, None] > cuts
    return [tpr[fpr<=q+1e-12].max() for q in [.01,.05]] + [area] + list(
        flags[~pos].mean(0)) + list(flags[pos].mean(0))


def evaluate(manifest, conditions, thresholds, legacy=None):
    records = []
    pos_all = manifest.label.eq('fake').to_numpy()
    progress = Progress('Score evaluation', len(conditions), 'conditions')
    for step, (condition, scores) in enumerate(conditions.items(), 1):
        for split, generator, ids in groups(manifest):
            pos = pos_all[ids]
            values = scores.iloc[ids].to_numpy()
            aurocs = auc(values[~pos], values[pos])
            for j, name in enumerate(scores.columns):
                results = operating(pos, values[:,j], thresholds[name].to_numpy())
                if legacy and name in legacy:
                    flags = values[:,j,None] > legacy[name]
                    old = [*flags[~pos].mean(0), *flags[pos].mean(0)]
                else:
                    old = [np.nan]*4
                records.append([split,generator,condition,name,aurocs[j],*results,*old])
        progress.update(step)
    return pd.DataFrame(records, columns=['split','generator','condition','score','auroc',
                          'tpr1_matched','tpr5_matched','mean_tpr_0_5',
                          'fpr5','fpr1','tpr5','tpr1','legacy_fpr5','legacy_fpr1',
                          'legacy_tpr5','legacy_tpr1'])


def summarize(table):
    rows = []
    for (split, name), part in table.groupby(['split','score']):
        pooled = part[part.generator=='all'].set_index('condition')
        per_gen = part[part.generator!='all']
        real_auc = pooled.loc['original','auroc']
        rows.append(dict(split=split,score=name,original=real_auc,
                         mean_auc=pooled.auroc.mean(),worst_condition=pooled.auroc.idxmin(),
                         worst_condition_auc=pooled.auroc.min(),
                         macro_auc=per_gen.auroc.mean(),
                         worst_generator=per_gen.groupby('generator').auroc.mean().idxmin(),
                         worst_generator_auc=per_gen.groupby('generator').auroc.mean().min(),
                         original_worst_generator_auc=per_gen[per_gen.condition=='original'].auroc.min(),
                         worst_generator_condition_auc=per_gen.auroc.min(),
                         generator_sd=per_gen.groupby('generator').auroc.mean().std(ddof=0),
                         mean_tpr1=pooled.tpr1_matched.mean(),
                         mean_tpr5=pooled.tpr5_matched.mean(),
                         mean_low_fpr=pooled.mean_tpr_0_5.mean(),
                         mean_fixed_fpr5=pooled.fpr5.mean(),
                         max_fixed_fpr5=pooled.fpr5.max()))
    return pd.DataFrame(rows)


def correlations(manifest, features, out):
    records = []
    for cond, values in features.items():
        for split, gen, ids in groups(manifest):
            for label in ['real','fake']:
                sub = values.loc[ids[manifest.label.iloc[ids].eq(label)], :]
                pearson = sub.corr()
                spearman = sub.corr(method='spearman')
                for a,b in itertools.combinations(sub.columns,2):
                    records.append((split,gen,cond,label,a,b,pearson.loc[a,b],spearman.loc[a,b]))
    save(pd.DataFrame(records,columns=['split','generator','condition','label','feature1','feature2',
                                      'pearson','spearman']),out,'correlation.csv.gz')


def overlaps(manifest, conditions, out, filename):
    records = []
    pos = manifest.label.eq('fake').to_numpy()
    ids = np.flatnonzero(manifest.split.eq('validation'))
    for condition,scores in conditions.items():
        sub = scores.iloc[ids]
        real = sub.to_numpy()[~pos[ids]]
        fake = sub.to_numpy()[pos[ids]]
        for rate in [.01,.05]:
            n = int(round(rate*len(real)))
            cuts = np.sort(real,axis=0)[len(real)-n-1]
            flags = fake > cuts
            fpr = (real > cuts).mean(0)
            for i,j in itertools.combinations(range(len(sub.columns)),2):
                a,b = flags[:,i],flags[:,j]
                records.append([condition,rate,sub.columns[i],sub.columns[j],
                                int(a.sum()),int(b.sum()),int((a&b).sum()),
                                int((a&~b).sum()),int((~a&b).sum()),fpr[i],fpr[j]])
    save(pd.DataFrame(records,columns=['condition','target_fpr','score1','score2','detected1',
        'detected2','both','only1','only2','actual_fpr1','actual_fpr2']),out,filename)


def shuffle(manifest, feature_sets, repeats, out, filename):
    """Permute each scalar independently within the same generator and label."""
    rng = np.random.default_rng(42)
    ids = np.flatnonzero(manifest.split.eq('validation'))
    val = manifest.iloc[ids].reset_index(drop=True)
    pos = val.label.eq('fake').to_numpy()
    strata = list(val.groupby(['generator','label']).indices.values())
    records = []
    progress = Progress('Scalar shuffle '+filename,len(feature_sets)*repeats,'repeats')
    done=0
    for condition,(frame,combinations) in feature_sets.items():
        a=frame.iloc[ids].to_numpy()
        coef=np.zeros((a.shape[1],len(combinations)))
        for j,cols in enumerate(combinations.values()):
            coef[frame.columns.get_indexer(cols),j]=1/len(cols)
        originals=a@coef
        orig=auc(originals[~pos],originals[pos])
        draws=[]
        for _ in range(repeats):
            permuted=a.copy()
            for idx in strata:
                for j in range(a.shape[1]):
                    permuted[idx,j]=a[rng.permutation(idx),j]
            scores=permuted@coef
            draws.append(auc(scores[~pos],scores[pos]))
            done+=1
            progress.update(done)
        draws=np.asarray(draws)
        for j,name in enumerate(combinations):
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            records.append([condition,name,orig[j],draws[:,j].mean(),lo,hi,
                            orig[j]-draws[:,j].mean(),repeats])
    save(pd.DataFrame(records,columns=['condition','score','original_auc','shuffle_auc',
        'shuffle_lo','shuffle_hi','auc_drop','repeats']),out,filename)


def paired_bootstrap(manifest, conditions, names, repeats, out, filename, references):
    """Use the same stratified image weights for all transformations and scores."""
    rng=np.random.default_rng(42)
    ids=np.flatnonzero(manifest.split.eq('validation'))
    val=manifest.iloc[ids].reset_index(drop=True)
    pos=val.label.eq('fake').to_numpy()
    strata=list(val.groupby(['generator','label']).indices.values())
    weights=np.empty((repeats,len(ids)),dtype=np.uint16)
    for j in range(repeats):
        draw=np.concatenate([rng.choice(idx,len(idx),replace=True) for idx in strata])
        weights[j]=np.bincount(draw,minlength=len(ids))
    wr,wf=weights[:,~pos],weights[:,pos]
    all_names=list(dict.fromkeys([*names,*references.values()]))
    estimates=[]
    draws_by_condition=[]
    records=[]
    progress=Progress('Paired bootstrap '+filename,len(conditions),'conditions')
    for step,(condition,frame) in enumerate(conditions.items(),1):
        sub=frame.iloc[ids][all_names].to_numpy()
        estimates.append(auc(sub[~pos],sub[pos]))
        samples=np.empty((repeats,len(all_names)))
        for k in range(len(all_names)):
            ix=np.unique(sub[:,k],return_inverse=True)[1].ravel()
            for r,(rw,fw) in enumerate(zip(wr,wf)):
                counts=np.bincount(ix[~pos],weights=rw,minlength=int(ix.max())+1)
                samples[r,k]=((counts.cumsum()-.5*counts)[ix[pos]]*fw).sum()/len(rw)/len(fw)
        draws_by_condition.append(samples)
        progress.update(step)
    def append(condition, point, samples):
        for name in names:
            k,ref=all_names.index(name),references[name]
            j=all_names.index(ref)
            lo,hi=np.quantile(samples[:,k]-samples[:,j],[.025,.975])
            records.append([condition,name,ref,point[k],point[k]-point[j],lo,hi])
    for cond,point,samples in zip(conditions,estimates,draws_by_condition):
        append(cond,point,samples)
    if len(conditions)>1:
        append('mean_conditions',np.mean(estimates,axis=0),np.mean(draws_by_condition,axis=0))
    save(pd.DataFrame(records,columns=['condition','score','reference','auc','delta','lo95','hi95']),
         out,filename)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('results/phase2b'))
    parser.add_argument('--output',type=Path,default=Path('results/phase2c'))
    parser.add_argument('--shuffle',type=int,default=100)
    parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    source,out=args.source,args.output
    out.mkdir(parents=True,exist_ok=True)
    marker=out/'complete.json'
    marker.unlink(missing_ok=True)
    cfg=json.loads((source/'config.json').read_text())
    manifest=pd.read_csv(source/'manifest.csv')
    assert manifest.path.is_unique and manifest.manifest_index.is_unique
    assert len(manifest)==32000 and set(manifest.split)=={'exploration','validation'}
    counts=manifest.groupby(['split','generator','label']).size()
    assert len(counts)==32 and (counts.loc['exploration']==800).all() and (counts.loc['validation']==1200).all()
    explore=manifest.split.eq('exploration')
    real_explore=explore & manifest.label.eq('real')
    conditions={}
    features={}
    raw_features=list(dict.fromkeys(col for col,_ in FEATURES.values()))
    for condition in cfg['conditions']:
        raw=pd.read_csv(source/condition/'per_image.csv.gz',usecols=['row',*raw_features,*BASELINES])
        assert np.array_equal(raw.row,np.arange(len(manifest))) and np.isfinite(raw).all().all()
        signed=pd.DataFrame({k:raw[col]*sign for k,(col,sign) in FEATURES.items()})
        if condition=='original':
            mean,std=normalization(signed,explore)
        z=(signed-mean)/std
        features[condition]=z
        scores=raw[BASELINES].copy()
        for name,cols in COMBINATIONS.items():
            scores[name]=z[cols].mean(axis=1)
        for k in z:
            scores['only_'+k]=z[k]
        conditions[condition]=scores
    cuts=fixed_thresholds(conditions['original'],real_explore)
    legacy={}
    for name in BASELINES:
        f=cfg['phase2a' if name=='B_drop4' else 'phase1']
        key='drop_04' if name=='B_drop4' else name
        legacy[name]=[f['exploration_real_thresholds'][key][str(q)] for q in (.95,.99)]
    table=evaluate(manifest,conditions,cuts,legacy)
    previous=pd.read_csv(source/'scores.csv')
    keys=['split','generator','condition','score']
    check=table[table.score.isin(BASELINES)].merge(previous,on=keys,suffixes=('_new','_old'),validate='1:1')
    assert len(check)==len(cfg['conditions'])*18*len(BASELINES)
    np.testing.assert_allclose(check.auroc_new,check.auroc_old,atol=1e-10)
    for name in ['fpr5','fpr1','tpr5','tpr1']:
        np.testing.assert_allclose(check['legacy_'+name+'_new'] if 'legacy_'+name+'_new' in check else check['legacy_'+name],check['fixed_'+name],atol=1e-10)
    save(table,out,'scores.csv')
    summary=summarize(table)
    save(summary,out,'summary.csv')
    new_names=list('EFGHIJK')
    selected=(summary[summary.split.eq('exploration') & summary.score.isin(new_names)]
              .sort_values('mean_auc',ascending=False).iloc[0].score)
    print('New combination selected on exploration condition mean:',selected,flush=True)

    # Weight sensitivity: choose only from exploration, then freeze the choice.
    weights={}
    for condition,z in features.items():
        weights[condition]=pd.DataFrame({f'{method}_{k:02d}':(k/10)*z[cols[0]]+(1-k/10)*z[cols[1]]
                                         for method,cols in WEIGHT_PAIRS.items() for k in range(11)})
    wt=evaluate(manifest,weights,fixed_thresholds(weights['original'],real_explore))
    save(wt,out,'weights.csv')
    ws=summarize(wt)
    ws['pair']=ws.score.str.rsplit('_',n=1).str[0]
    ws['alpha']=ws.score.str.rsplit('_',n=1).str[-1].astype(int)/10
    selections=[]
    for pair in WEIGHT_PAIRS:
        sub=ws[(ws.split=='exploration')&(ws.pair==pair)]
        for objective in ['original','mean_auc']:
            row=sub.sort_values([objective,'alpha'],ascending=[False,True]).iloc[0]
            val=ws[(ws.split=='validation')&(ws.score==row.score)].iloc[0]
            selections.append([pair,objective,row.alpha,row[objective],val[objective],
                               val.original,val.mean_auc,val.worst_condition_auc,val.max_fixed_fpr5])
    save(ws,out,'weight_summary.csv')
    save(pd.DataFrame(selections,columns=['pair','objective','alpha','exploration_objective',
        'validation_objective','validation_original','validation_mean','validation_worst','max_fpr5']),
        out,'weight_selection.csv')

    # Original plus one or more response scores. Response is defined for these
    # specific original-to-transformed pairs in the existing cache.
    response=conditions['original'][['B','B_drop4']].copy()
    response_shuffle={}
    response_params={}
    for base in ['B','B_drop4']:
        r=pd.DataFrame({'orig':conditions['original'][base]})
        for transform in ['jpeg50','resize64','blur2']:
            r[transform]=r.orig-conditions[transform][base]
        rmean,rstd=normalization(r,explore)
        response_params[base]={'mean':rmean.to_dict(),'sample_std':rstd.to_dict()}
        z=(r-rmean)/rstd
        for transform in ['jpeg50','resize64','blur2']:
            response[f'{base}_response_{transform}']=z[transform]
        combinations={f'{base}_{k}':['orig',*ts] for k,ts in RESPONSES.items()}
        for name,cols in combinations.items():
            response[name]=z[cols].mean(axis=1)
        response_shuffle[base]=(z,combinations)
    response_table=evaluate(manifest,{'original':response},fixed_thresholds(response,real_explore))
    save(response_table,out,'response_scores.csv')
    save(summarize(response_table),out,'response_summary.csv')

    correlations(manifest,features,out)
    overlaps(manifest,conditions,out,'overlap.csv')
    overlaps(manifest,{'original':response},out,'response_overlap.csv')
    shuffle_sets={'B':['adj','rank'],'B_drop4':WEIGHT_PAIRS['B_drop4'],**{k:COMBINATIONS[k] for k in new_names}}
    shuffle(manifest,{cond:(z,shuffle_sets) for cond,z in features.items()},args.shuffle,out,'shuffle.csv')
    shuffle(manifest,response_shuffle,args.shuffle,out,'response_shuffle.csv')
    # Baseline score and selected fixed hypotheses, with joint uncertainty over
    # repeated transformations of the same 19,200 validation images.
    compare=['B','G',selected]
    compare=list(dict.fromkeys(compare))
    paired_bootstrap(manifest,conditions,compare,args.bootstrap,out,'bootstrap.csv',
                     {k:'B_drop4' for k in compare})
    response_names=[k for k in response if '_R' in k]
    paired_bootstrap(manifest,{'original':response},response_names,args.bootstrap,out,'response_bootstrap.csv',
                     {k:k.rsplit('_',1)[0] for k in response_names})
    config=dict(images=len(manifest),conditions=list(conditions),seed=42,
                combinations=COMBINATIONS,features=FEATURES,mean=mean.to_dict(),sample_std=std.to_dict(),
                thresholds=cuts.to_dict(),response_parameters=response_params,selected=selected,
                shuffle=args.shuffle,bootstrap=args.bootstrap)
    marker.write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Complete:',out,flush=True)


if __name__=='__main__':
    main()
