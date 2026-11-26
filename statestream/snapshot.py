"""Everything a rollout carries from block to block, so that a block can be drawn again: latents, the generator's KV and
cross-attention caches, the memory state, the agent's events and text, and the agent's stream decoder."""
import copy

import torch

from .memory import S
from .vlm import VIEW


def _clone(x):
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clone(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_clone(v) for v in x)
    if isinstance(x, set):
        return set(x)
    try:
        return copy.deepcopy(x)
    except Exception:
        return x


def take(pipe, out, ev, st, texts, cur, cond, rho, rho_cmd):
    return dict(out=out.clone(), kv=[{k: (v.clone() if torch.is_tensor(v) else v) for k, v in c.items()} for c in pipe.kv_cache1],
                xa=[{k: (v.clone() if torch.is_tensor(v) else v) for k, v in c.items()} for c in pipe.crossattn_cache],
                S=_clone(dict(S)), ev=_clone(ev), st=_clone(st), texts=list(texts), loc=(cur, _clone(cond), _clone(rho), rho_cmd),
                view=(VIEW["n"], len(VIEW["frames"]), _clone(VIEW["vae"].model._feat_map)))


def restore(pipe, out, ev, st, texts, sn):
    """back to the snapshot (in place); returns the loop variables (cur, cond, rho, rho_cmd)"""
    out.copy_(sn["out"])
    for caches, saved in ((pipe.kv_cache1, sn["kv"]), (pipe.crossattn_cache, sn["xa"])):
        for c, c0 in zip(caches, saved):
            for k, v in c0.items():
                if torch.is_tensor(v):
                    c[k].copy_(v)
                else:
                    c[k] = v
    S.clear()
    S.update(_clone(sn["S"]))
    ev[:] = _clone(sn["ev"])
    st.clear()
    st.update(_clone(sn["st"]))
    texts[:] = list(sn["texts"])
    VIEW["n"] = sn["view"][0]
    del VIEW["frames"][sn["view"][1]:]
    VIEW["vae"].model._feat_map = _clone(sn["view"][2])
    cur, cond, rho, rho_cmd = sn["loc"]
    return cur, _clone(cond), _clone(rho), rho_cmd
