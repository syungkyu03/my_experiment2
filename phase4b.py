"""Frozen ViT replication at 224 px and Real-source crossing at 512 px."""
import argparse
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
for thread_variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(thread_variable, '1')

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Subset

from backbone import Backbone, DINO_BACKBONES
from dataset import Images
from phase2b import Views, atomic_csv
from progress import Progress
from spectral import normalize

DEVICE = 'cuda:0'
METHODS = ('Global', 'Local', 'Ensemble')
MODELS = {
    'dinov3-l': DINO_BACKBONES['vit-l'],
    'dinov2-l': ('facebook/dinov2-large', '47b73ee'),
    'clip-l': ('openai/clip-vit-large-patch14', '32bd642'),
}
CONDITIONS = ('original', 'jpeg95', 'jpeg70')
FEATURES = ['angular_rank', 'angular_adj']
ADJ = [f'adj_{i:02d}' for i in range(1, 23)]
SEED = 42
PILOT_PER_STRATUM = 500
PILOT_EXTERNAL_IDS = 500


def json_write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def freeze_manifest(path, rows):
    if path.exists():
        previous = pd.read_csv(path, dtype=str, keep_default_na=False)
        expected = rows.fillna('').astype(str).reset_index(drop=True)
        if not previous.equals(expected):
            raise ValueError(f'Manifest changed for {path}. Use a new output directory.')
    else:
        atomic_csv(rows, path)


def pick(frame, n, rng):
    if len(frame) < n:
        raise ValueError(f'Need {n} eligible rows, found {len(frame)}')
    return frame.loc[rng.choice(frame.index.to_numpy(), n, replace=False)]


def genimage_panel(rows, n):
    """ImageNet photos may be copied across GenImage generator folders."""
    rng = np.random.default_rng(SEED)
    selected = []
    seen_real = set()
    generators = sorted(rows.generator.unique())
    if len(generators) != 8:
        raise ValueError('Phase 2B manifest must contain eight GenImage generators')
    for split, label in [('exploration', 'real'), ('validation', 'real'), ('validation', 'fake')]:
        for gen in generators:
            pool = rows[(rows.split == split) & (rows.label == label) & (rows.generator == gen)]
            if label == 'real':
                pool = pool[~pool.photo_id.isin(seen_real)].drop_duplicates('photo_id')
            chosen = pick(pool, n, rng)
            if label == 'real':
                seen_real.update(chosen.photo_id)
            selected.append(chosen)
    return pd.concat(selected).sort_values('source_row').reset_index(drop=True)


def paired_external(rows):
    real = rows[rows.label.eq('real')]
    fake = rows[rows.label.eq('fake')]
    counts = fake.groupby('image_id').generator.nunique()
    ids = set(real.image_id) & set(counts[counts.eq(9)].index)
    if (len(real) != 999 or len(fake) != 9000 or len(ids) != 999
            or rows.duplicated(['label', 'generator', 'image_id']).any()):
        raise ValueError('Expected 999 Real IDs and 9 complete Synthbuster generator sets')
    return rows[rows.image_id.isin(ids)].reset_index(drop=True)


def panel_inputs(args):
    gen = pd.read_csv(args.phase2b / 'manifest.csv', keep_default_na=False)
    gen['source_row'] = np.arange(len(gen))
    gen['photo_id'] = gen.path.map(lambda p: Path(p).stem.lower())
    orig = pd.read_csv(args.phase1 / 'manifest.csv', keep_default_na=False)
    idx = gen.manifest_index.to_numpy()
    keys = ['path','generator','label','split']
    if not gen[keys].equals(orig.iloc[idx][keys].reset_index(drop=True)):
        raise ValueError('Phase 2B IDs do not match Phase 1 manifest')
    if args.genimage_root:
        old_root = Path(read_json(args.phase1 / 'config.json')['data_root'])
        gen['path'] = gen.path.map(lambda p: str(args.genimage_root / Path(p).relative_to(old_root)))
    ext = pd.read_csv(args.phase3 / 'manifest.csv', keep_default_na=False)
    ext['source_row'] = np.arange(len(ext))
    if args.synthbuster_root:
        def relocate(row):
            base = args.synthbuster_root / 'orig' / row.label
            if row.label == 'fake':
                base /= row.generator
            return str(base / Path(row.path).name)
        ext['path'] = [relocate(row) for row in ext.itertuples()]
    return gen, orig, paired_external(ext)


class HuggingFaceCLS:
    def __init__(self, key):
        from huggingface_hub import snapshot_download
        from transformers import AutoImageProcessor, CLIPVisionModel, Dinov2Model

        repo, revision = MODELS[key]
        snapshot = snapshot_download(repo, revision=revision,
                                     allow_patterns=['*.json', '*.safetensors'])
        processor = AutoImageProcessor.from_pretrained(snapshot, local_files_only=True)
        model_type = CLIPVisionModel if key == 'clip-l' else Dinov2Model
        model, loading = model_type.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            output_loading_info=True,
        )
        parameter_names = set(dict(model.named_parameters()))
        missing = sorted(parameter_names.intersection(loading.get('missing_keys', [])))
        if missing or loading.get('mismatched_keys'):
            raise RuntimeError(f'{key}: incomplete vision checkpoint, missing={missing}')
        self.model = model.eval().requires_grad_(False).to(DEVICE)
        self.mean = torch.tensor(processor.image_mean, device=DEVICE)[None, :, None, None]
        self.std = torch.tensor(processor.image_std, device=DEVICE)[None, :, None, None]
        encoder = getattr(self.model, 'vision_model', self.model).encoder
        self.blocks = encoder.layers if key == 'clip-l' else encoder.layer
        if len(self.blocks) != 24:
            raise ValueError(f'{key}: expected 24 Transformer blocks')

    def __call__(self, images):
        states = []

        def capture(_block, _inputs, output):
            tokens = output[0] if isinstance(output, (tuple, list)) else output
            states.append(tokens[:, 0, :].clone())

        hooks = [block.register_forward_hook(capture) for block in self.blocks]
        try:
            self.model(pixel_values=(images - self.mean) / self.std)
        finally:
            for hook in hooks:
                hook.remove()
        return torch.stack(states, dim=1)


def load_model(key):
    print(f'[Model] Loading {key} on {DEVICE}', flush=True)
    if key != 'dinov3-l':
        return HuggingFaceCLS(key)
    model = Backbone(DEVICE, backbone='vit-l')

    def forward(x):
        return model.forward_with_block_cls((x - model.mean) / model.std)[2]

    return forward


def checked_shard(path, indices):
    with np.load(path, allow_pickle=False) as data:
        cls = data['cls']
        valid = np.array_equal(data['indices'], indices)
    if not valid or cls.shape != (len(indices),24,1024) or cls.dtype != np.float32:
        raise ValueError(f'Invalid CLS cache {path}')
    if not np.isfinite(cls).all():
        raise ValueError(f'Non-finite CLS cache {path}')
    return cls


def read_selected(root, folder, indices, full_n):
    """Read only shards containing at least one selected original row."""
    batch = int(read_json(root / 'config.json')['batch_size'])
    ids = np.asarray(indices, dtype=int)
    if pd.Index(ids).has_duplicates or np.any((ids < 0) | (ids >= full_n)):
        raise ValueError('Invalid CLS manifest indices')
    order = np.argsort(ids)
    offsets = ids[order] // batch * batch
    for start in np.unique(offsets):
        slots = order[offsets == start]
        expected = np.arange(start, min(start + batch, full_n))
        cls = checked_shard(folder / f'{start:06d}.npz', expected)
        yield slots, cls[ids[slots] - start]


def extract_shards(rows, directory, size, condition, key, model, args):
    """Atomic batch checkpoints, skipping completed shards on resume."""
    directory.mkdir(parents=True, exist_ok=True)
    freeze_manifest(directory / 'manifest.csv', rows)
    config = dict(model=list(MODELS[key]), size=size, condition=condition, batch_size=args.batch_size)
    info = directory / 'config.json'
    if info.exists() and read_json(info) != config:
        raise ValueError(f'Extraction configuration changed in {directory}')
    json_write(info, config)
    pending = []
    for start in range(0,len(rows),args.batch_size):
        ids = np.arange(start,min(start+args.batch_size,len(rows)))
        path = directory / f'{start:06d}.npz'
        if path.exists():
            checked_shard(path,ids)
        else:
            pending.extend(ids)
    if pending:
        if model is None:
            model = load_model(key)
        dataset = (Images(rows.to_dict('records'),224,resample=Image.Resampling.BILINEAR)
                   if size == 224 else Views(rows,condition))
        loader = DataLoader(Subset(dataset,pending),batch_size=args.batch_size,
                            num_workers=args.workers,pin_memory=True)
        progress = Progress(f'{key} {size} {condition}',len(rows),'images',initial=len(rows)-len(pending))
        done = len(rows)-len(pending)
        with torch.inference_mode():
            for batch in loader:
                ids, pixels = batch[:2]
                indices = ids.numpy()
                cls = model(pixels.to(DEVICE,non_blocking=True)).float().cpu().numpy()
                if cls.shape != (len(ids),24,1024) or not np.isfinite(cls).all():
                    raise ValueError(f'{key}: invalid block CLS tensor {cls.shape}')
                path = directory / f'{int(indices[0]):06d}.npz'
                tmp = path.with_suffix('.partial')
                with tmp.open('wb') as stream:
                    np.savez(stream,indices=indices,cls=cls)
                tmp.replace(path)
                done += len(ids)
                progress.update(done)
    else:
        print(f'[Cache] {directory}: {len(rows):,} images', flush=True)
    return model


def new_shards(directory,n,batch):
    for start in range(0,n,batch):
        ids = np.arange(start,min(start+batch,n))
        yield ids, checked_shard(directory / f'{start:06d}.npz',ids)


def geometry_batches(rows, shards, title, common=True):
    """Reduce CLS batches to per-image metrics and group direction sums."""
    groups = list(rows.groupby(['label','generator']).indices.items()) if common else []
    group_codes = np.zeros(len(rows),dtype=int)
    for j,(_,ids) in enumerate(groups):
        group_codes[ids] = j
    sums = np.zeros((len(groups),23,1024),dtype=np.float64)
    adj = np.empty((len(rows),22))
    rank = np.empty(len(rows))
    seen = np.zeros(len(rows),dtype=bool)
    progress = Progress(title,len(rows),'images')
    with torch.inference_mode():
        for ids, cls in shards:
            if seen[ids].any():
                raise ValueError(f'Duplicated feature rows in {title}')
            u = normalize(normalize(torch.as_tensor(cls,device=DEVICE)).diff(dim=1))
            gram = u @ u.transpose(1,2)
            adj[ids] = gram.diagonal(1,dim1=-2,dim2=-1).cpu().numpy()
            rank[ids] = (gram.diagonal(dim1=-2,dim2=-1).sum(1)
                         / torch.linalg.eigvalsh(gram)[:,-1]).cpu().numpy()
            for group in np.unique(group_codes[ids]) if common else ():
                mask = torch.as_tensor(group_codes[ids] == group,device=DEVICE)
                sums[group] += u[mask].sum(0,dtype=torch.float64).cpu().numpy()
            seen[ids] = True
            progress.update(int(seen.sum()))
    if not seen.all() or not np.isfinite(rank).all() or not np.isfinite(adj).all():
        raise ValueError(f'Incomplete geometry in {title}')
    scores = pd.DataFrame(adj,columns=ADJ)
    scores['angular_adj'] = adj.mean(axis=1)
    scores['angular_rank'] = rank
    return scores, {group:vec for (group,_),vec in zip(groups,sums)}


def calibrate(real):
    mu, sd = real[FEATURES].mean(), real[FEATURES].std(ddof=1)
    if not np.isfinite(sd).all() or (sd<=0).any():
        raise ValueError('Degenerate calibration')
    calib = dict(mean=mu.to_dict(),sample_std=sd.to_dict(),real_n=len(real))
    s = add_scores(real,calib)
    calib['thresholds'] = {method:{str(q):float(s[method].quantile(1-q/100,interpolation='higher'))
                                  for q in [1,5]} for method in METHODS}
    return calib


def add_scores(data, calib):
    out = data.copy()
    z = (out[FEATURES] - pd.Series(calib['mean'])) / pd.Series(calib['sample_std'])
    out['Global'] = -out.angular_rank
    out['Local'] = -out.angular_adj
    out['Ensemble'] = -z.mean(axis=1)
    return out


def evaluate(data,calib):
    fake = data.label.eq('fake').to_numpy()
    records = []
    for method in METHODS:
        score = data[method].to_numpy()
        fpr,tpr,_ = roc_curve(fake,score,drop_intermediate=False)
        r = score[~fake]
        f = score[fake]
        record = dict(method=method,real_n=len(r),fake_n=len(f),auroc=roc_auc_score(fake,score),
                      real_score_mean=r.mean(),fake_score_mean=f.mean(),
                      real_score_sd=r.std(ddof=1),fake_score_sd=f.std(ddof=1),
                      score_gap=f.mean()-r.mean())
        record['cohen_d'] = record['score_gap'] / np.sqrt(((len(r)-1)*r.var(ddof=1)
                           +(len(f)-1)*f.var(ddof=1))/(len(r)+len(f)-2))
        for q in ['1','5']:
            cut = calib['thresholds'][method][q]
            record.update({f'fixed_fpr{q}':(r>cut).mean(),f'fixed_tpr{q}':(f>cut).mean(),
                           f'tpr_at_fpr{q}':tpr[fpr<=int(q)/100].max()})
        records.append(record)
    return pd.DataFrame(records)


def cohorts(rows, shared_real=False):
    yield 'all', rows
    for gen in sorted(rows.loc[rows.label == 'fake','generator'].unique()):
        fake = rows[(rows.label == 'fake') & (rows.generator == gen)]
        real = rows[rows.label == 'real']
        local = real[real.generator == gen]
        yield gen, pd.concat([local if len(local) and not shared_real else real,fake])


def common_components(data, sums):
    """Products of group mean vectors with the finite-sample diagonal removed."""
    def components(label,subset):
        n = len(subset)
        total = sum(sums[(label,g)] for g in subset.generator.unique())
        mu = total/n
        norms = np.linalg.norm(mu,axis=1)
        dot = (mu[:-1]*mu[1:]).sum(axis=1)
        same = subset[ADJ].mean().to_numpy()
        cross = (n*dot-same)/(n-1)
        lengths = norms[:-1]*norms[1:]
        cosine = np.divide(dot,lengths,out=np.full(22,np.nan),where=lengths>1e-12)
        return dict(same=same,common=cross,excess=same-cross,direction=cosine,
                    length=lengths,mean_dot=dot)

    records = []
    for name, part in cohorts(data):
        real, fake = [components(label,part[part.label == label]) for label in ['real','fake']]
        gap = {key:fake[key]-real[key] for key in fake}
        angle = gap['direction']*(real['length']+fake['length'])/2
        strength = gap['length']*(real['direction']+fake['direction'])/2
        for i in range(22):
            record = dict(generator=name,pair=i+1,relative_depth=i/21,
                          angle_term=angle[i],length_term=strength[i])
            for label,values in [('real',real),('fake',fake),('gap',gap)]:
                record.update({f'{label}_{key}':value[i] for key,value in values.items()})
            records.append(record)
    return pd.DataFrame(records)


def geom_summary(depth,data):
    rows = []
    by_generator = depth[depth.generator != 'all']
    fake_weights = data[data.label == 'fake'].generator.value_counts()
    for name, part in depth.groupby('generator'):
        m = part.mean(numeric_only=True)
        cross = m.gap_common
        if name == 'all':
            within = by_generator.groupby('generator').gap_common.mean()
            cross = np.average(within,weights=fake_weights.loc[within.index])
        late = part[part.pair>=19].gap_same
        early = part[part.pair<19].gap_same
        total = m.gap_same
        rows.append(dict(generator=name,real_adj=m.real_same,fake_adj=m.fake_same,adj_gap=total,
                         direction_gap=m.gap_direction,class_common_gap=m.gap_common,
                         within_group_common_gap=cross,within_group_residual_gap=total-cross,
                         common_fraction=cross/total if abs(total)>1e-3 else np.nan,
                         angle_term=m.angle_term,length_term=m.length_term,
                         late_mean_gap=late.mean(),early_mean_gap=early.mean(),
                         late_minus_rest=late.mean()-early.mean(),
                         late_absolute_share=abs(late).sum()/abs(part.gap_same).sum()))
    return pd.DataFrame(rows)
def draw_intervals(frames, repeats):
    """Joint bootstrap of gaps and AUROCs across models or Real sources."""
    metadata = pd.concat([d[['cluster','stratum']] for d in frames.values()]).drop_duplicates()
    if not metadata.cluster.is_unique:
        raise ValueError('A bootstrap cluster spans multiple strata')
    lookup = pd.Series(np.arange(len(metadata)),index=metadata.cluster)
    strata = list(metadata.reset_index(drop=True).groupby('stratum').indices.values())
    samples = {name:[] for name in frames}
    plans = {}
    for name,d in frames.items():
        ids = lookup.loc[d.cluster].to_numpy()
        fake = d.label.eq('fake').to_numpy()
        orders = []
        for method in METHODS:
            score = d[method].to_numpy()
            order = np.argsort(score,kind='stable')
            ties = np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
            orders.append((ids[order],fake[order],ties))
        plans[name] = (ids,fake,d.angular_adj.to_numpy(),orders)
    rng = np.random.default_rng(SEED)
    for start in range(0,repeats,32):
        m = min(32,repeats-start)
        weights = np.empty((m,len(metadata)),dtype=np.int32)
        for idx in strata:
            weights[:,idx] = rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=m)
        for name,(ids,fake,adj,orders) in plans.items():
            w = weights[:,ids]
            gap = ((w[:,fake] @ adj[fake])/w[:,fake].sum(1)
                   -(w[:,~fake] @ adj[~fake])/w[:,~fake].sum(1))
            estimates = [gap]
            for order,y,ties in orders:
                w = weights[:,order]
                r = np.add.reduceat(w*(~y),ties,axis=1)
                f = np.add.reduceat(w*y,ties,axis=1)
                estimates.append(((r.cumsum(axis=1)-r*.5)*f).sum(1)/(r.sum(1)*f.sum(1)))
            samples[name].append(np.stack(estimates,axis=1))
    return {name:np.concatenate(val) for name,val in samples.items()}


def write_intervals(path,frames,repeats,reference):
    print(f'[Bootstrap] {path.name}: {repeats:,} paired replicates',flush=True)
    samples = draw_intervals(frames,repeats)
    records = []
    for name,draws in samples.items():
        for col,metric in enumerate(['adj_gap',*METHODS]):
            low,high = np.quantile(draws[:,col],[.025,.975])
            dlo,dhi = np.quantile(draws[:,col]-samples[reference][:,col],[.025,.975])
            d=frames[name]
            y=d.label.eq('fake')
            estimate=(d.loc[y,'angular_adj'].mean()-d.loc[~y,'angular_adj'].mean()
                      if metric=='adj_gap' else roc_auc_score(y,d[metric]))
            records.append(dict(comparison=name,metric=metric,estimate=estimate,lo95=low,hi95=high,
                                delta_ref_lo95=dlo,delta_ref_hi95=dhi,reference=reference))
    atomic_csv(pd.DataFrame(records),path)


def phase4b(args, gen, original, ext):
    out = args.output / 'backbones'
    out.mkdir(parents=True,exist_ok=True)
    gen = genimage_panel(gen,PILOT_PER_STRATUM)
    ext_ids = np.random.default_rng(SEED).choice(sorted(ext.image_id.unique()),PILOT_EXTERNAL_IDS,replace=False)
    ext = ext[ext.image_id.isin(ext_ids)].reset_index(drop=True)
    gen['cluster'] = 'gen:' + gen.source_row.astype(str)
    gen['stratum'] = gen.label + ':' + gen.generator
    ext['cluster'] = 'ext:' + ext.image_id
    ext['stratum'] = 'external_id'
    ext['split'] = 'validation'
    panels = {'GenImage':gen,'Synthbuster':ext}
    all_perf, all_depth, all_geom = [],[],[]
    paired = {name:{} for name in panels}
    for key,size in [(k,224) for k in MODELS]+[('dinov3-l',512)]:
        tag = f'{key}_{size}'
        analysis = out / tag
        analysis.mkdir(exist_ok=True)
        model = None
        for name,rows in panels.items():
            freeze_manifest(analysis / f'{name}_manifest.csv',rows)
            explore = rows.split.eq('exploration').to_numpy()
            validation = rows[~explore].reset_index(drop=True)
            if size == 224:
                directory = args.output / 'features' / tag / name
                model = extract_shards(rows,directory,size,'original',key,model,args)
                def shards():
                    slots = np.full(len(rows),-1,dtype=int)
                    slots[~explore] = np.arange(len(validation))
                    for ids,cls in new_shards(directory,len(rows),args.batch_size):
                        valid = slots[ids]>=0
                        if valid.any():
                            yield slots[ids[valid]],cls[valid]
                if name == 'GenImage':
                    train = rows[explore].reset_index(drop=True)
                    train_slots = np.full(len(rows),-1,dtype=int)
                    train_slots[explore] = np.arange(len(train))
                    def training_shards():
                        for ids,cls in new_shards(directory,len(rows),args.batch_size):
                            keep = train_slots[ids]>=0
                            if keep.any():
                                yield train_slots[ids[keep]],cls[keep]
                    train_data,_ = geometry_batches(train,training_shards(),f'{tag} calibration',common=False)
                    calib = calibrate(train_data)
            else:
                if name == 'GenImage':
                    calib = phase1_calibration(args,original,rows.loc[explore,'manifest_index'])
                    cache_root,folder,full = args.phase1,args.phase1/'features',len(original)
                    ids = validation.manifest_index
                else:
                    cache_root,folder = args.phase3,args.phase3/'features'/'original'
                    full = len(pd.read_csv(args.phase3/'manifest.csv',usecols=['image_id']))
                    ids = validation.source_row

                def shards():
                    yield from read_selected(cache_root,folder,ids,full)

            scores,sums = geometry_batches(validation,shards(),f'{tag} {name}')
            scored = add_scores(pd.concat([validation,scores],axis=1),calib)
            atomic_csv(scored,analysis / f'{name}_scores.csv.gz')
            paired[name][tag] = scored
            depth = common_components(scored,sums)
            all_depth.append(depth.assign(backbone=tag,dataset=name))
            all_geom.append(geom_summary(depth,scored).assign(backbone=tag,dataset=name))
            for label,part in cohorts(scored):
                all_perf.append(evaluate(part,calib).assign(backbone=tag,dataset=name,generator=label))
        json_write(analysis/'calibration.json',calib)
        del model
        torch.cuda.empty_cache()
    atomic_csv(pd.concat(all_perf,ignore_index=True),out/'performance.csv')
    atomic_csv(pd.concat(all_geom,ignore_index=True),out/'geometry.csv')
    atomic_csv(pd.concat(all_depth,ignore_index=True),out/'depth.csv')
    for name,frames in paired.items():
        write_intervals(out/f'{name}_bootstrap.csv',frames,args.bootstrap,'dinov3-l_224')
    json_write(out/'complete.json',dict(backbones=list(MODELS),bootstrap=args.bootstrap,seed=SEED))


def phase1_calibration(args,original,subset=None):
    path = args.phase1.with_name(args.phase1.name + '_combinations') / 'per_image.csv'
    sel = original[(original.split == 'exploration') & (original.label == 'real')]
    if len(sel) != 20000:
        raise ValueError(f'Expected 20,000 Phase 1 exploration Real images, found {len(sel)}')
    if subset is not None:
        sel = sel.loc[subset]
    if path.exists():
        scores = pd.read_csv(path,usecols=['manifest_index','label','split']+FEATURES).set_index('manifest_index',verify_integrity=True)
        scores = scores.loc[sel.index]
        if not scores[['label','split']].equals(sel[['label','split']]):
            raise ValueError('Phase 1 calibration scores do not match manifest')
        return calibrate(scores)
    print('[Calibration] Reusing Phase 1 exploration Real CLS',flush=True)
    scores,_ = geometry_batches(sel,read_selected(args.phase1,args.phase1/'features',sel.index,len(original)),
                                'Phase 1 Real calibration',common=False)
    return calibrate(scores)


def existing_source_scores(args, rows, condition, source):
    root = args.phase3 if source == 'external' else args.phase2b
    if source == 'external':
        path = root/'per_image'/f'{condition}.csv.gz'
        if path.is_file():
            keys = ['image_id','label','generator']
            frame = pd.read_csv(path,usecols=keys+FEATURES).set_index(keys,verify_integrity=True)
            return frame.loc[pd.MultiIndex.from_frame(rows[keys])].reset_index(drop=True)
        folder = root/'features'/condition
        if folder.is_dir():
            n = len(pd.read_csv(root/'manifest.csv',usecols=['image_id']))
            scores,_ = geometry_batches(rows,read_selected(root,folder,rows.source_row,n),
                                        f'Phase 3 {condition} CLS',common=False)
            return scores[FEATURES]
    else:
        path = root/condition/'per_image.csv.gz'
        if path.is_file():
            frame = pd.read_csv(path,usecols=['row']+FEATURES).set_index('row',verify_integrity=True)
            return frame.loc[rows.source_row].reset_index(drop=True)
        if condition == 'original':
            root = args.phase1
            n = len(pd.read_csv(root/'manifest.csv',usecols=['label']))
            scores,_ = geometry_batches(rows,read_selected(root,root/'features',rows.manifest_index,n),
                                        'Phase 1 GenImage CLS',common=False)
            return scores[FEATURES]
    return None


def fit_source_input(args,rows,condition,source,model):
    metrics = existing_source_scores(args,rows,condition,source)
    if metrics is not None:
        if not np.isfinite(metrics[FEATURES].to_numpy()).all():
            raise ValueError(f'{source} {condition}: invalid cached score')
        print(f'[Reuse] {source} {condition}: {len(rows):,} existing scores',flush=True)
    else:
        folder = args.output/'features'/'source_512'/source/condition
        model = extract_shards(rows,folder,512,condition,'dinov3-l',model,args)
        metrics,_ = geometry_batches(rows,new_shards(folder,len(rows),args.batch_size),
                                     f'{source} 512 {condition}',common=False)
    return pd.concat([rows.reset_index(drop=True),metrics[FEATURES]],axis=1),model


def source_cross(args,gen,original,ext):
    out = args.output/'source_cross'
    out.mkdir(parents=True,exist_ok=True)
    folder = args.coco
    files = sorted(folder.glob('*.jpg'))
    if len(files) != 5000:
        raise ValueError(f'Expected 5,000 COCO val2017 JPEGs in {folder}, found {len(files)}')
    rng = np.random.default_rng(SEED)
    calibration_ids = original.query("split == 'exploration' and label == 'real'").path.map(lambda path:Path(path).stem.lower())
    gen_real = gen[(gen.label == 'real') & (gen.split == 'validation')
                   & ~gen.photo_id.isin(calibration_ids)].drop_duplicates('photo_id')
    gen_real = pick(gen_real,999,rng).sort_values('source_row').reset_index(drop=True)
    gen_real['cluster'] = 'gen:' + gen_real.photo_id
    gen_real['stratum'] = 'genimage_real'
    ext = ext.copy()
    ext['cluster'] = 'ext:' + ext.image_id
    ext['stratum'] = 'external_id'
    coco = pd.DataFrame(dict(path=[str(p.resolve()) for p in files]))
    coco = pick(coco,999,rng).sort_values('path').reset_index(drop=True)
    coco['label'] = 'real'
    coco['generator'] = 'COCO'
    coco['cluster'] = 'coco:' + coco.path.map(lambda p:Path(p).stem)
    coco['stratum'] = 'coco_real'
    populations = {'external':ext,'genimage':gen_real,'coco':coco}
    for name,panel in populations.items():
        freeze_manifest(out/f'{name}_manifest.csv',panel)
    calib = phase1_calibration(args,original)
    json_write(out/'calibration.json',calib)
    all_perf = []
    model = None
    for condition in CONDITIONS:
        result = {}
        for source,rows in populations.items():
            result[source],model = fit_source_input(args,rows,condition,source,model)
        fake = result['external'].query("label=='fake'")
        sources = {'RAISE':result['external'].query("label=='real'"),
                   'GenImage':result['genimage'],'COCO':result['coco']}
        comparable = {}
        for source,real in sources.items():
            combined = pd.concat([real,fake],ignore_index=True)
            scored = add_scores(combined,calib)
            comparable[source] = scored
            for name,part in cohorts(scored,shared_real=True):
                extra = {'adj_gap':part[part.label=='fake'].angular_adj.mean()-part[part.label=='real'].angular_adj.mean(),
                         'rank_gap':part[part.label=='fake'].angular_rank.mean()-part[part.label=='real'].angular_rank.mean()}
                all_perf.append(evaluate(part,calib).assign(condition=condition,real_source=source,
                                                             generator=name,**extra))
        for source,frame in result.items():
            atomic_csv(add_scores(frame,calib),out/f'{condition}_{source}_scores.csv.gz')
        write_intervals(out/f'{condition}_bootstrap.csv',comparable,args.bootstrap,'RAISE')
    all_perf = pd.concat(all_perf,ignore_index=True)
    atomic_csv(all_perf,out/'performance.csv')
    check = all_perf.groupby(['condition','generator','method'])[['fixed_tpr1','fixed_tpr5']].nunique()
    if (check != 1).any().any():
        raise ValueError('Fixed-threshold TPR changed despite shared Fake images')
    json_write(out/'complete.json',dict(conditions=list(CONDITIONS),bootstrap=args.bootstrap,seed=SEED))


def main():
    from dotenv import load_dotenv

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase1',type=Path,default=Path('outputs/phase1'))
    p.add_argument('--phase2b',type=Path,default=Path('outputs/phase2b'))
    p.add_argument('--phase3',type=Path,default=Path('outputs/phase3'))
    p.add_argument('--coco',type=Path,default=Path('../COCO/val2017'))
    p.add_argument('--output',type=Path,default=Path('outputs/phase4b'))
    p.add_argument('--genimage-root',type=Path)
    p.add_argument('--synthbuster-root',type=Path)
    p.add_argument('--stage',choices=['all','backbones','source'],default='all')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=2000)
    args = p.parse_args()
    if min(args.batch_size,args.bootstrap)<1 or args.workers<0:
        p.error('Invalid batch size, bootstrap count, or workers')
    load_dotenv(Path(__file__).resolve().parent/'.env')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU 0 unavailable')
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    if args.stage in ('all','source') and len(list(args.coco.glob('*.jpg'))) != 5000:
        p.error(f'Provide the extracted COCO val2017 directory: {args.coco}')
    gen,original,ext = panel_inputs(args)
    for stage,func in [('backbones',phase4b),('source',source_cross)]:
        if args.stage in ('all',stage):
            folder = 'backbones' if stage=='backbones' else 'source_cross'
            (args.output/folder/'complete.json').unlink(missing_ok=True)
            print(f'[Stage] {stage}',flush=True)
            func(args,gen,original,ext)
    print(f'[Done] {args.output}',flush=True)


if __name__ == '__main__':
    main()
