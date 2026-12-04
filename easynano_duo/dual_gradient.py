"""Model-independent serial gradient collection; no optimizer update in callbacks."""
import gc
import math
import torch

def collect_serial_gradients(logits, evaluations, weights, trainable_mask, merge='weighted_mean'):
    if merge not in {'weighted_mean','unit_norm_mean'}:
        raise ValueError('Unknown merge mode')
    names=list(evaluations)
    if len(names)!=2 or set(weights)!=set(names):
        raise ValueError('Exactly two objectives with matching weights required')
    if any(not math.isfinite(weights[n]) or weights[n]<=0 for n in names):
        raise ValueError('Weights must be finite and positive')
    mask=trainable_mask.to(device=logits.device,dtype=torch.bool)
    if mask.shape!=logits.shape or not mask.any():
        raise ValueError('Invalid trainable mask')
    frozen=logits.detach().clone(); gradients={}; metrics={}
    for name, evaluate in evaluations.items():
        if not torch.equal(logits.detach(),frozen):
            raise RuntimeError('Logits changed between objective evaluations')
        loss, detail=evaluate(logits)
        if loss.ndim!=0 or not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite/non-scalar '+name+' loss')
        grad=torch.autograd.grad(loss,logits,retain_graph=False,create_graph=False)[0].detach()
        if not torch.isfinite(grad).all():
            raise FloatingPointError('Nonfinite '+name+' gradient')
        gradients[name]=grad.masked_fill(~mask,0)
        metrics[name]={'loss':float(loss.detach()),**detail}
        del loss,grad
        gc.collect()
        if logits.device.type=='mps':torch.mps.empty_cache()
    if not torch.equal(logits.detach(),frozen):
        raise RuntimeError('Objective callback changed shared logits')
    g0,g1=[gradients[n]for n in names];n0=g0.norm();n1=g1.norm()
    cosine=float((g0*g1).sum()/(n0*n1)) if n0>0 and n1>0 else None
    diagnostic={'gradient_norms':{n:float(g.norm())for n,g in gradients.items()},'gradient_cosine':cosine,'conflicting':cosine is not None and cosine<0,'merge':merge,'evaluation_order':names,'same_logits_verified':True}
    total_weight=sum(weights.values());combined=torch.zeros_like(logits)
    for name,g in gradients.items():
        if merge=='unit_norm_mean':g=g/g.norm().clamp_min(1e-12)
        combined.add_(g,alpha=weights[name]/total_weight)
    if not torch.isfinite(combined).all():raise FloatingPointError('Nonfinite merged gradient')
    diagnostic['merged_gradient_norm']=float(combined.norm())
    return combined,metrics,diagnostic
