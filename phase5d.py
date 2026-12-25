"""Phase 5D: compare VAE reconstruction directions across photo sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase5c import ADJ, EIGEN, FEATURES, auc_pair_bootstrap, read, roc, unit

SOURCES = ('COCO', 'GenImage', 'RAISE')
BLOCKS = {'global': EIGEN, 'local': ADJ, 'joint': FEATURES}
QUALITY = ['mse', 'psnr', 'ssim_luma', 'hf_fraction']
SCALARS = ['angular_rank', 'angular_adj']
VIEWS = ('original', 'vae')


def save(frame, path):
    suffix = '.csv.gz' if path.name.endswith('.csv.gz') else '.csv'
    temporary = path.with_name(path.name.removesuffix(suffix) + '.tmp' + suffix)
    pd.DataFrame(frame).to_csv(temporary, index=False)
    temporary.replace(path)


def select_photos(args, gen_eval, raise_ids):
    path = args.gen_manifest or args.phase1 / 'manifest.csv'
    if not path.exists() and args.gen_manifest is None:
        path = args.phase1 / 'exploration' / 'per_image.csv'
    gen = pd.read_csv(path, usecols=['path', 'label', 'split', 'generator'])
    gen['image_id'] = gen.path.map(lambda p: Path(p).stem.lower())
    pool = gen.query("label == 'real' and split == 'exploration'").sort_values('path')
    validation_ids = set(gen_eval.image_id)
    if not validation_ids:
        raise ValueError('A Phase 1 validation manifest is required to check GenImage separation')
    pool = pool.loc[~pool.image_id.isin(validation_ids)].drop_duplicates('image_id')
    groups = list(pool.groupby('generator'))
    if len(groups) != 8 or min(len(g) for _, g in groups) < 625:
        raise ValueError('Expected 625 unique exploration photos from each of 8 GenImage folders')
    rng = np.random.default_rng(42)
    selected = pd.concat([g.iloc[rng.choice(len(g), 625, replace=False)] for _, g in groups])
    if args.genimage_root:
        selected['path'] = selected.path.map(
            lambda p: str(args.genimage_root.joinpath(*Path(p).parts[-4:])))
    gen = selected.assign(source='GenImage')[['source', 'image_id', 'path']]
    files = sorted(p for p in args.raise_dir.iterdir() if p.suffix.lower() == '.png')
    raise_paths = {p.stem.lower(): p for p in files}
    if set(raise_paths) != set(raise_ids) or len(files) != len(raise_ids):
        raise ValueError('RAISE PNG IDs must match the 999 Phase 3 Real IDs')
    photos = pd.concat([gen, pd.DataFrame([
        dict(source='RAISE', image_id=i, path=str(raise_paths[i])) for i in sorted(raise_ids)
    ])], ignore_index=True)
    photos = photos.sort_values(['source', 'image_id']).reset_index(drop=True)
    stats = [Path(p).stat() for p in photos.path]
    return photos.assign(bytes=[s.st_size for s in stats], mtime_ns=[s.st_mtime_ns for s in stats])


def verify_views(frame, photos):
    actual = pd.MultiIndex.from_frame(frame[['source', 'image_id', 'condition']])
    expected = {(s, i, c) for s, i in photos[['source','image_id']].itertuples(index=False)
                for c in VIEWS}
    if not actual.is_unique or set(actual) != expected:
        raise ValueError('Image-condition cache does not match the extraction manifest')
    if not np.isfinite(frame[SCALARS + FEATURES + QUALITY].to_numpy()).all():
        raise ValueError('Nonfinite extraction cache')


def extract(args, photos):
    import torch
    from dotenv import load_dotenv
    from phase5b import (Backbone, DistortionMetrics, GEOMETRY, VAE_ID, VAE_REVISION,
                         DINO_BACKBONES, load_vae, measure_geometry, open_base,
                         reconstruct, to_tensor)
    from progress import Progress

    manifest_path = args.output / 'extraction_manifest.csv'
    config_path = args.output / 'extraction_config.json'
    config = dict(protocol=1, size=512, precision='float32', vae=[VAE_ID,VAE_REVISION],
                  backbone=list(DINO_BACKBONES['vit-l']), chunk=64)
    if config_path.exists():
        if json.loads(config_path.read_text()) != config or not photos.equals(
                pd.read_csv(manifest_path, dtype={'image_id': str})):
            raise ValueError('Extraction configuration or input files changed. Use a new output directory.')
    else:
        save(photos, manifest_path)
        config_path.write_text(json.dumps(config, indent=2))
    cache = args.output / 'cache'
    cache.mkdir(exist_ok=True)
    final = args.output / 'new_pairs.csv.gz'
    if final.exists():
        result = pd.read_csv(final, dtype={'image_id': str})
        verify_views(result, photos)
        return result
    models = None
    result = []
    progress = Progress('Phase 5D paired extraction', len(photos), 'photos')
    with ThreadPoolExecutor(max_workers=args.workers) as cpu, torch.inference_mode():
        for start in range(0, len(photos), 64):
            part = photos.iloc[start:start+64]
            file = cache / f'{start:06d}.csv.gz'
            if file.exists():
                chunk = pd.read_csv(file, dtype={'image_id': str})
            else:
                if models is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError('CUDA GPU 0 unavailable')
                    torch.cuda.set_device(0)
                    load_dotenv(Path(__file__).resolve().parent / '.env')
                    models = load_vae('cuda:0'), Backbone('cuda:0', backbone='vit-l'), DistortionMetrics(512,'cuda:0')
                vae, backbone, distortion = models
                rows = []
                for offset in range(0, len(part), args.batch_size):
                    batch = part.iloc[offset:offset+args.batch_size]
                    original = to_tensor(list(cpu.map(open_base, batch.path)), 'cuda:0')
                    recon = to_tensor(reconstruct(vae, original, args.vae_batch_size), 'cuda:0')
                    for name, pixels in zip(VIEWS, (original,recon)):
                        values = torch.cat((measure_geometry(backbone,pixels),distortion(original,pixels)),dim=1)
                        rows.append(pd.DataFrame(values.cpu().numpy(),columns=GEOMETRY+QUALITY).assign(
                            source=batch.source.to_numpy(), image_id=batch.image_id.to_numpy(), condition=name))
                chunk = pd.concat(rows,ignore_index=True)
                verify_views(chunk,part)
                save(chunk,file)
            verify_views(chunk,part)
            result.append(chunk)
            progress.update(min(start+64,len(photos)))
    frame = pd.concat(result,ignore_index=True)
    save(frame,final)
    return frame


def assemble_pairs(coco, new):
    pairs = {}
    for source, frame in pd.concat([coco,new],ignore_index=True).groupby('source'):
        real, recon = [frame[frame.condition.eq(c)].set_index('image_id').sort_index() for c in VIEWS]
        if not real.index.is_unique or not real.index.equals(recon.index):
            raise ValueError(f'Unpaired or duplicate IDs in {source}')
        for f in (real,recon):
            f['early'] = f[ADJ[:18]].mean(axis=1)
            f['late'] = f[ADJ[-4:]].mean(axis=1)
        pairs[source] = (real,recon)
    return pairs


def feature_stats(f):
    return f[FEATURES].mean(), f[FEATURES].std().clip(lower=1e-9)


def analyze(args, pairs, gen, ext_views, coco_ref, calibration):
    out = args.output
    rng = np.random.default_rng(42)
    reals = {s: pairs[s][0] for s in SOURCES}
    shared = reals['COCO'].loc[coco_ref]
    _, shared_sd = feature_stats(shared)
    delta = {s: pairs[s][1].select_dtypes('number') - pairs[s][0].select_dtypes('number')
             for s in SOURCES}
    for frame in (*reals.values(),*delta.values()):
        rank, adj = SCALARS
        if 'ensemble' in frame:
            continue
        frame['ensemble'] = -sum(frame[c] / calibration['sample_std'][c] for c in SCALARS)/2
    summaries, similarities, quality = [], [], []
    boot_means = {}
    print('[5D-1/2] Paired changes and cross-source directions', flush=True)
    for source in SOURCES:
        d = delta[source].copy()
        d['both_decrease'] = (d.angular_rank.lt(0)&d.late.lt(0)).astype(float)
        cols = SCALARS + ['early','late','ensemble','both_decrease'] + FEATURES
        x = d[cols].to_numpy()
        draws = np.concatenate([rng.multinomial(len(x),np.full(len(x),1/len(x)),size=min(64,args.bootstrap-i))@x/len(x)
                                for i in range(0,args.bootstrap,64)])
        boot_means[source] = pd.DataFrame(draws,columns=cols)
        for j, col in enumerate(cols):
            v = x[:,j]
            lo,hi = np.quantile(draws[:,j],[.025,.975])
            summaries.append(dict(source=source,feature=col,n=len(v),mean=v.mean(),median=np.median(v),
                                  dz=v.mean()/v.std(ddof=1) if v.std(ddof=1) else np.nan,
                                  decrease=(v<0).mean(),ci_low=lo,ci_high=hi))
        q = pairs[source][1][QUALITY].assign(hf_delta=d.hf_fraction)
        for key, group in q.groupby(pd.cut(q.psnr,[-np.inf,23,26,29,32,np.inf]),observed=True):
            quality.append(dict(source=source,psnr_bin=str(key),n=len(group),
                                **group.mean().to_dict(),**d.loc[group.index,SCALARS+['early','late']].mean().to_dict()))
    save(summaries,out/'paired_effects.csv')
    save(quality,out/'quality_by_psnr.csv')
    segments = BLOCKS | {'early':ADJ[:18],'late':ADJ[-4:]}
    for mode in ['raw','shared','source_specific']:
        scales = {s: (shared_sd if mode=='shared' else feature_stats(reals[s])[1]
                      if mode=='source_specific' else pd.Series(1.,index=FEATURES)) for s in SOURCES}
        for name, cols in segments.items():
            for i,s in enumerate(SOURCES):
                for t in SOURCES[i+1:]:
                    a,b = [(delta[k][cols].mean()/scales[k][cols]).to_numpy() for k in (s,t)]
                    u,v = [(boot_means[k][cols]/scales[k][cols]).to_numpy() for k in (s,t)]
                    cos = np.sum(u*v,axis=1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
                    lo,hi = np.quantile(cos,[.025,.975])
                    similarities.append(dict(mode=mode,block=name,source=s,target=t,cosine=unit(a)@unit(b),
                                             ci_low=lo,ci_high=hi,pearson=np.corrcoef(a,b)[0,1],
                                             sign_agreement=(np.sign(a)==np.sign(b)).mean(),
                                             source_norm=np.linalg.norm(a),target_norm=np.linalg.norm(b)))
            for s in SOURCES:
                for repeat in range(30):
                    left,right = np.split(rng.permutation(len(delta[s]))[:998],2)
                    d = delta[s][cols]/scales[s][cols]
                    similarities.append(dict(mode=mode,block=name,source=s,target=s,repeat=repeat,
                                             cosine=unit(d.iloc[left].mean())@unit(d.iloc[right].mean())))
    save(similarities,out/'direction_similarity.csv')
    fig,ax = plt.subplots(figsize=(10,4),layout='constrained')
    for s in SOURCES:
        values = boot_means[s][ADJ].quantile([.025,.975]).to_numpy()
        ax.plot(range(1,23),delta[s][ADJ].mean(),label=s,marker='.')
        ax.fill_between(range(1,23),*values,alpha=.12)
    ax.axhline(0,color='gray',lw=.8)
    ax.set(xlabel='Adjacent update pair',ylabel='Reconstruction - original cosine')
    ax.legend()
    fig.savefig(out/'depth_profiles.png',dpi=150)
    plt.close(fig)

    print('[5D-3/4/5] Cross-fitting, score shifts and source mixtures', flush=True)
    folds = np.array_split(rng.permutation(reals['RAISE'].index.to_numpy()),5)
    gen_folds = np.array_split(rng.permutation(gen.image_id.unique()),5)
    hold_coco = reals['COCO'].drop(index=coco_ref)
    coco_folds = np.array_split(rng.permutation(hold_coco.index.to_numpy()),5)
    gen_real = gen[gen.label.eq('real')]
    external = {key: f[f.image_id.isin(reals['RAISE'].index)] for key,f in ext_views.items()}
    source_recipes = [(s,) for s in SOURCES]
    mixtures = [('COCO','GenImage'),('COCO','RAISE'),('GenImage','RAISE'),SOURCES]
    records, shifts, fits, bootstrap_data = [], [], [], {}
    for fold, ids in enumerate(folds):
        pool = {'COCO': shared,'GenImage':reals['GenImage'],'RAISE':reals['RAISE'].drop(index=ids)}
        eval_gen = gen[gen.image_id.isin(gen_folds[fold])]
        eval_ext = {k:f[f.image_id.isin(ids)] for k,f in external.items()}
        eval_real = {'COCO':hold_coco.loc[coco_folds[fold]],
                     'GenImage':gen_real[gen_real.image_id.isin(gen_folds[fold])],
                     'RAISE':reals['RAISE'].loc[ids]}
        held = {s:pd.concat([eval_real[s].assign(label='real',generator='real'),
                           (eval_gen if s=='GenImage' else eval_ext['original']).query("label=='fake'")])
                for s in SOURCES}
        split = {k:rng.permutation(f.index.to_numpy()) for k,f in pool.items()}

        def report(test, scores, cut, dataset, experiment, method, scale, block):
            y = test.label.eq('fake').to_numpy()
            names = test.generator.to_numpy()
            groups = ['all',*sorted(set(names[y]))] if experiment=='transfer' else ['all']
            for g in groups:
                use = np.ones(len(y),bool) if g=='all' else ((y&(names==g))|(~y if dataset=='Synthbuster' else ~y&(names==g)))
                yy,v = y[use],scores[use]
                if len(np.unique(yy)) != 2:
                    continue
                auc,t1,t5 = roc(yy,v)
                records.append(dict(fold=fold,dataset=dataset,experiment=experiment,method=method,
                                    scale=scale,block=block,generator=g,n_real=(~yy).sum(),n_fake=yy.sum(),
                                    auroc=auc,tpr_at_1=t1,tpr_at_5=t5,
                                    fpr1=(v[~yy]>=cut[0]).mean(),fpr5=(v[~yy]>=cut[1]).mean(),
                                    tpr1=(v[yy]>=cut[0]).mean(),tpr5=(v[yy]>=cut[1]).mean()))

        for dataset,test in [('GenImage',eval_gen),('Synthbuster',eval_ext['original'])]:
            baseline = -sum((test[c]-calibration['mean'][c])/calibration['sample_std'][c] for c in SCALARS)/2
            cut = [calibration['thresholds']['Ensemble'][str(p)] for p in [1,5]]
            report(test,baseline.to_numpy(),cut,dataset,'transfer','Ensemble','GenImage','baseline')
            bootstrap_data[fold,dataset] = {'Ensemble':baseline.to_numpy(), 'labels':test.label.eq('fake').to_numpy(),
                                            'cluster':test.image_id.to_numpy()}
        for recipe, full in [(r, False) for r in source_recipes+mixtures] + [(r, True) for r in source_recipes]:
            size = 750//len(recipe)
            method = '+'.join(recipe) + (' full' if full else '')
            training = {s: (split[s] if full else split[s][:size]) for s in recipe}
            for s, selected in training.items():
                fits.extend(dict(fold=fold, recipe=method,source=s,image_id=i) for i in selected)
            raw = np.mean([delta[s].loc[training[s],FEATURES].mean().to_numpy() for s in recipe],axis=0)
            raw = pd.Series(raw,index=FEATURES)
            train_real = pd.concat([pool[s].loc[training[s]] for s in recipe])
            target = next((s for s in SOURCES if s not in recipe),None) if len(recipe)==2 else None
            scales = {s:pool[s] for s in SOURCES} if len(recipe)==1 else {'COCO':shared,'mixed':train_real}
            if full:
                scales = {'COCO':shared}
            for scale, reference in scales.items():
                mu,sd = feature_stats(reference)
                for block,cols in BLOCKS.items():
                    if len(recipe)>1 and block!='local':
                        continue
                    weight = unit((raw[cols]/sd[cols]).to_numpy())/sd[cols].to_numpy()
                    center = mu[cols].to_numpy()
                    def score(f):
                        return (f[cols].to_numpy()-center)@weight
                    cut = np.quantile(score(reference),[.99,.95],method='higher')
                    for dataset,test in [('GenImage',eval_gen),('Synthbuster',eval_ext['original'])]:
                        values = score(test)
                        report(test,values,cut,dataset,'transfer',method,scale,block)
                        if scale=='COCO' and len(recipe)==1 and block=='local' and not full:
                            bootstrap_data[fold,dataset][method] = values
                    if block=='local' and not full:
                        if scale=='COCO':
                            for dataset,fakes in [('GenImage',eval_gen),('Synthbuster',eval_ext['original'])]:
                                for s,f in eval_real.items():
                                    test = pd.concat([f.assign(label='real',generator='real'),
                                                      fakes.query("label=='fake'")])
                                    report(test,score(test),cut,dataset+'/'+s,'real_source_cross',method,scale,block)
                        for condition,test in eval_ext.items():
                            report(test,score(test),cut,condition,'postprocessing',method,scale,block)
                        if target and scale=='mixed':
                            test = held[target]
                            report(test,score(test),cut,target,'leave_one_source_out',method,scale,block)
                    if recipe==('COCO',) and scale=='COCO' and full:
                        for s,f in eval_real.items():
                            original = score(f)
                            shifts.append(dict(fold=fold,source=s,block=block,n=len(f),
                                               mean=original.mean(),sd=original.std(ddof=1),
                                               fpr1=(original>=cut[0]).mean(),fpr5=(original>=cut[1]).mean()))
    save(fits,out/'direction_reference_ids.csv')
    save([dict(fold=i,source=s,image_id=j) for i in range(5)
          for s,items in zip(SOURCES,(coco_folds,gen_folds,folds)) for j in items[i]],
         out/'evaluation_ids.csv')
    save(shifts,out/'original_score_distributions.csv')

    # Every method is evaluated within each fold, so fold-specific offsets never affect AUROC.
    perf = pd.DataFrame(records)
    save(perf,out/'evaluation_by_fold.csv')
    metrics = ['auroc','tpr_at_1','tpr_at_5','fpr1','fpr5','tpr1','tpr5']
    keys = ['dataset','experiment','method','scale','block','generator']
    summary = perf.groupby(keys,as_index=False)[metrics].mean()
    save(summary,out/'evaluation_summary.csv')
    save(summary.query("generator != 'all'").groupby(keys[:-1]).auroc.agg(
        macro='mean',worst='min').reset_index(),out/'generator_summary.csv')
    history = []
    mu,sd = feature_stats(shared)
    cols = ADJ
    weight = unit((delta['COCO'].loc[coco_ref,cols].mean()/sd[cols]).to_numpy())/sd[cols].to_numpy()
    for dataset,frame in [('GenImage',gen),('Synthbuster',ext_views['original'])]:
        y = frame.label.eq('fake').to_numpy()
        v = (frame[cols].to_numpy()-mu[cols].to_numpy())@weight
        auc,t1,t5 = roc(y,v)
        history.append(dict(dataset=dataset,n_real=(~y).sum(),n_fake=y.sum(),auroc=auc,tpr_at_1=t1,tpr_at_5=t5))
    save(history,out/'phase5c_reference.csv')
    print('[Bootstrap] Paired AUROC intervals', flush=True)
    intervals = []
    for dataset in ('GenImage','Synthbuster'):
        methods = ['Ensemble',*SOURCES]
        results = []
        for fold in range(5):
            d = bootstrap_data[fold,dataset]
            results.append(auc_pair_bootstrap(d['labels'],np.column_stack([d[m] for m in methods]),
                                              d['cluster'],args.bootstrap,rng))
        boot = np.mean(results,axis=0)
        for i,m in enumerate(methods):
            for j,reference in enumerate(methods):
                if i!=j:
                    lo,hi = np.quantile(boot[:,i]-boot[:,j],[.025,.975])
                    intervals.append(dict(dataset=dataset,method=m,reference=reference,low=lo,high=hi))
    save(intervals,out/'transfer_bootstrap.csv')

    # Use the fixed Phase 5C COCO coordinate system for the descriptive comparison.
    mu,sd = feature_stats(shared)
    raw = delta['COCO'].loc[coco_ref,ADJ].mean()/sd[ADJ]
    weight = unit(raw.to_numpy())
    originals = {s: ((reals[s][ADJ]-mu[ADJ])/sd[ADJ]).to_numpy() for s in SOURCES}
    vectors = {s:(delta[s][ADJ]/sd[ADJ]).to_numpy() for s in SOURCES}
    save([dict(source=s,target=t,cosine=(b@weight)/np.linalg.norm(b) if np.any(b) else np.nan,
               score_shift=b@weight)
          for s in SOURCES for t in SOURCES if s!=t
          for b in [originals[s].mean(0)-originals[t].mean(0)]],out/'source_shift_alignment.csv')
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,arr,title in zip(axes,(originals,vectors),('Original features','Paired reconstruction change')):
        rng_plot = np.random.default_rng(42)
        sample = {s:x[rng_plot.choice(len(x),min(999,len(x)),replace=False)] for s,x in arr.items()}
        common = np.concatenate(list(sample.values()))
        center = common.mean(0)
        _,_,vt = np.linalg.svd(common-center,full_matrices=False)
        for s,x in sample.items():
            xy = (x-center)@vt[:2].T
            ax.scatter(*xy.T,s=5,alpha=.2,label=s)
        ax.set(title=title,xlabel='PC1',ylabel='PC2')
    axes[0].legend()
    fig.savefig(out/'source_pca.png',dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase1',type=Path,default=Path('outputs/phase1'))
    p.add_argument('--phase3',type=Path,default=Path('outputs/phase3'))
    p.add_argument('--phase5b',type=Path,default=Path('outputs/phase5b'))
    p.add_argument('--coco-split',type=Path,default=Path('results/phase5c/coco_split.csv'))
    p.add_argument('--gen-manifest',type=Path)
    p.add_argument('--genimage-root',type=Path)
    p.add_argument('--raise-dir',type=Path,default=Path('../Synthbuster/orig/real'))
    p.add_argument('--output',type=Path,default=Path('outputs/phase5d'))
    p.add_argument('--analysis-only',action='store_true')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--vae-batch-size',type=int,default=2)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=2000)
    args = p.parse_args()
    if min(args.batch_size,args.vae_batch_size,args.workers,args.bootstrap)<1:
        p.error('Batch sizes, workers and bootstrap must be positive')
    geo = args.phase3/'per_image'
    gen = read(geo/'genimage_validation.csv.gz',['label','generator'])
    valid = pd.read_csv(args.phase1/'validation/per_image.csv',
                        usecols=['path','label','generator','angular_delta/stable_rank'])
    if not gen[['label','generator']].equals(valid[['label','generator']]) or not np.allclose(
            gen.angular_rank,valid['angular_delta/stable_rank'],atol=5e-5):
        raise ValueError('Phase 1 and Phase 3 GenImage validation row order differs')
    gen['image_id'] = valid.path.map(lambda p:Path(p).stem.lower())
    ext = {p.name.removesuffix('.csv.gz'):read(p,['label','generator','image_id'])
           for p in sorted(geo.glob('*.csv.gz')) if p.name!='genimage_validation.csv.gz'}
    expected = {'original','blur1','crop','jpeg70','jpeg85','jpeg95','resize256','resize256_jpeg85'}
    if set(ext)!=expected:
        raise ValueError('Expected the 8 Phase 3 Synthbuster conditions')
    keys = ['image_id','label','generator']
    if any(not f[keys].equals(ext['original'][keys]) for f in ext.values()):
        raise ValueError('Synthbuster condition manifests do not align')
    raise_ids = ext['original'].query("label=='real'").image_id
    coco = read(args.phase5b/'per_image.csv.gz',['condition','image_id']+QUALITY)
    coco = coco[coco.condition.isin(VIEWS)].assign(source='COCO')
    if args.coco_split.exists():
        split = pd.read_csv(args.coco_split,dtype={'image_id':str})
    else:
        # Recreate the Phase 5C split from its sorted string IDs and initial seed.
        ids = np.array(sorted(coco.image_id.unique()))
        reference = np.random.default_rng(42).permutation(len(ids))[:4000]
        split = pd.DataFrame({'image_id':ids,'split':np.where(
            np.isin(np.arange(len(ids)),reference),'reference','holdout')})
        print('[COCO] Recreated the Phase 5C split from seed 42',flush=True)
    coco_ref = split.query("split=='reference'").image_id
    if len(coco_ref)!=4000 or len(split)!=5000 or set(split.image_id)!=set(coco.image_id):
        raise ValueError('Expected the Phase 5C 4000/1000 COCO split')
    original_ext = ext['original']
    matched = original_ext[original_ext.image_id.isin(raise_ids)]
    if len(gen)!=60000 or len(raise_ids)!=999 or len(matched)!=9990 or len(original_ext)!=9999 or (
            not matched.groupby('image_id').size().eq(10).all()
            or matched.duplicated(keys).any()):
        raise ValueError('Unexpected Phase 3 evaluation IDs or generator counts')
    calibration = json.loads((args.phase5b/'complete.json').read_text())['calibration']
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'complete.json').unlink(missing_ok=True)
    save(split,args.output/'coco_split.csv')
    if args.analysis_only:
        photos = pd.read_csv(args.output/'extraction_manifest.csv',dtype={'image_id':str})
        new = pd.read_csv(args.output/'new_pairs.csv.gz',dtype={'image_id':str})
        verify_views(new,photos)
    else:
        photos = select_photos(args,gen.query("label=='real'"),raise_ids)
        new = extract(args,photos)
    pairs = assemble_pairs(coco,new)
    if [len(pairs[s][0]) for s in SOURCES]!=[5000,5000,999]:
        raise ValueError('Wrong source sizes')
    if set(pairs['GenImage'][0].index)&set(gen.query("label=='real'").image_id):
        raise ValueError('GenImage reference and evaluation IDs overlap')
    if set(pairs['RAISE'][0].index)!=set(raise_ids):
        raise ValueError('RAISE reference IDs differ from Phase 3')
    analyze(args,pairs,gen,ext,coco_ref,calibration)
    (args.output/'complete.json').write_text(json.dumps(dict(seed=42,bootstrap=args.bootstrap,
        reference_per_fold=750, folds=5, synthbuster_matched_real=999,synthbuster_matched_fake=8991,
        pairs={s:len(pairs[s][0]) for s in SOURCES}),indent=2))
    print(f'Completed Phase 5D: {args.output}',flush=True)


if __name__=='__main__':
    main()
