"""Spectral and directional statistics using the small depth Gram matrix."""
import numpy as np
import torch

def normalize(x):
    norm = x.norm(dim=-1, keepdim=True)
    if (norm == 0).any():
        raise ValueError('Zero vector in normalized features')
    return x / norm

def matrices(c):
    d = c.diff(dim=1)
    return {'raw': c, 'unit': normalize(c), 'centered': c-c.mean(1,keepdim=True),
            'delta': d, 'unit_delta': normalize(d),
            'angular_delta': normalize(normalize(c).diff(dim=1))}

def spectral(x):
    g = x @ x.transpose(-1,-2)
    e, v = torch.linalg.eigh(g)
    e, v = e.flip(-1).clamp_min(0), v.flip(-1)
    s = e.sqrt()
    p = e/e.sum(-1,keepdim=True)
    q = s/s.sum(-1,keepdim=True)
    cumulative = p.cumsum(-1).clamp(0,1)
    cumulative[:,-1] = 1
    def effective(a):
        return (-(a*a.clamp_min(1e-30).log()).sum(-1)).exp()
    stats = {'stable_rank': 1/p[:,0], 'effective_rank': effective(q),
             'energy_effective_rank': effective(p), 'participation_ratio': 1/p.square().sum(-1)}
    for t in (80,90,95,99):
        stats[f'r{t}'] = (cumulative < t/100).sum(-1)+1
    error = 1-(v.square()*e[:,None,:]).cumsum(-1)/g.diagonal(dim1=-2,dim2=-1).clamp_min(1e-30)[:,:,None]
    return stats, s, p, cumulative, error[:,:,:-1].clamp(0,1), g

def direction(g):
    n = g.shape[-1]
    i,j = torch.triu_indices(n,n,1,device=g.device)
    stats, lag = {}, {}
    for name, a in [('signed',g),('absolute',g.abs()),('squared',g.square())]:
        values = a[:,i,j]
        stats[name+'_mean'] = values.mean(-1)
        for label, lo, hi in [('adjacent',1,1),('near',2,4),('middle',5,10),('far',11,n-1)]:
            stats[name+'_'+label] = values[:,(j-i>=lo)&(j-i<=hi)].mean(-1)
        lag[name] = torch.stack([a.diagonal(k,dim1=-2,dim2=-1).mean(-1) for k in range(1,n)],-1)
    stats['positive_alignment'] = g[:,i,j].clamp_min(0).mean(-1)
    stats['negative_alignment'] = (-g[:,i,j]).clamp_min(0).mean(-1)
    return stats, lag
