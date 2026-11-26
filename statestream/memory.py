"""Generator-side memory of StateStream on a frozen LongLive-1.3B (training-free).

LongLive keeps a 3-latent sink (the opening latents, absolute time 0..2) and a 12-latent local window. StateStream turns the sink
into a layered world memory that the agent edits only after it has verified a change:

  base layer     the sink. A verified change of an opening object writes the newest block into the sink, inside the
                 command's scope only (`commit_region`); the written tokens keep their commit-time RoPE.
  entity layers  a verified newcomer (or a moved / removed thing) gets its own K/V (newest latents, its region), placed at the
                 sink's time and shifted to where it is now. Every query reads an entity only inside the entity's region
                 (+ent_gamma there, -beta_ent elsewhere); stale base-layer tokens (old versions) get -beta_old.
  word binding   the words of a bound thing are read only inside its region (cross-attention bias -bind_beta outside).
  leading        a thing that moves or leaves has its memory led one step ahead of where it is (closed loop), and the
                 places it left are not read in the recent window.
  pull-back fix  at latents 132 and 201 LongLive's time RoPE of the queries comes back into phase with the absolute-position
                 sink, and the picture snaps back to the opening. In that block the sink and the entity memories (which sit at
                 the sink's time) are not read (-beta_old).

All state of one rollout lives in the module-level dict `S`; `install` patches LongLive's attention to read it.
"""
import math

import torch
import torch.nn.functional as F

# the shared state the patched attention reads (reset per video by rollout.reset_state)
S = dict(on=False, rho=None, acc=None, n=0, sub_idx=None, n_sink=3 * 1560, bind=[], bind_cur=[], bind_beta=0.0, ents=[],
         ent_k=None, ent_v=None, layer=-1, route=None, old_mask=None, nc_vars=set(), releasing=set(), t0=0, stale=[],
         prob_eps=1e-3, snap_block=False, layers={7, 8, 13, 18, 28})


def set_sink_size(pipe, n):
    for m in pipe.generator.model.modules():
        if type(m).__name__ == "CausalWanSelfAttention":
            m.sink_size = n


# ------------------------------------------------------------------ attention patches
def install(pipe):
    from self_forcing.wan_longlive.modules import model as M, causal_model as CM
    orig_attention = CM.attention

    def xattn_forward(self, x, context, context_lens, crossattn_cache=None):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                crossattn_cache["is_init"] = True
                crossattn_cache["k"] = self.norm_k(self.k(context)).view(b, -1, n, d)
                crossattn_cache["v"] = self.v(context).view(b, -1, n, d)
            k, v = crossattn_cache["k"], crossattn_cache["v"]
        else:
            k, v = self.norm_k(self.k(context)).view(b, -1, n, d), self.v(context).view(b, -1, n, d)
        L = q.shape[1]
        need_rho = S["on"] and S["sub_idx"] is not None and getattr(self, "_scope_layer", -1) in S["layers"]
        bind = S["on"] and S["bind_beta"] > 0 and len(S["bind_cur"]) > 0
        track = bind and getattr(self, "_scope_layer", -1) in S["layers"]
        if not (need_rho or bind):
            out = M.flash_attention(q, k, v, k_lens=context_lens)
            return self.o(out.flatten(2))
        Sk = k.shape[1]
        m = torch.zeros(1, 1, L, Sk, device=q.device, dtype=torch.float32)
        if context_lens is not None:
            m[..., int(context_lens[0]):] = float("-inf")
        m0 = m
        if bind:
            m = m.clone()
            for en in S["bind_cur"]:
                if en.get("free"):
                    continue                            # the active command acts on it: it may go anywhere
                outside = (~en["region"]).float().repeat(L // en["region"].numel())        # [L], the region tiled per frame
                m[0, 0][:, en["idx"]] -= S["bind_beta"] * outside[:, None]
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=m.to(q.dtype))
        if track:                                       # where do the bound words want to act (without the binding)?
            pr = (qt.float() @ kt.float().transpose(-1, -2) * d ** -0.5 + m0).softmax(-1)
            for en in S["bind_cur"]:
                mass = pr[..., en.get("tidx", en["idx"])].sum(-1).mean(1)[0]
                en["acc"] = mass if en.get("acc") is None else en["acc"] + mass
                en["n"] = en.get("n", 0) + 1
        if need_rho:                                    # the scope map: cross-attention mass of the command's subject words
            logits = qt.float() @ kt.float().transpose(-1, -2) * d ** -0.5 + m
            mass = logits.softmax(-1)[..., S["sub_idx"]].sum(-1).mean(1)[0]  # [L]
            S["acc"] = mass if S["acc"] is None else S["acc"] + mass
            S["n"] += 1
        out = out.transpose(1, 2)
        return self.o(out.flatten(2))
    M.WanT2VCrossAttention.forward = xattn_forward

    def attention_wrap(q, k, v, *a, **kw):
        if S["on"] and S["ent_k"] is not None and S["layer"] >= 0 and not a and not kw:
            # the entity layers' own keys / values, re-positioned to where they are now, join the context
            k = torch.cat([k, S["ent_k"][S["layer"]].expand(k.shape[0], -1, -1, -1).to(k.dtype)], 1)
            v = torch.cat([v, S["ent_v"][S["layer"]].expand(v.shape[0], -1, -1, -1).to(v.dtype)], 1)
        R = S["route"]
        if S["on"] and R is not None and q.shape[1] == S["n_sink"] and k.shape[1] > S["n_sink"] and not a and not kw:
            # layered memory: each query reads only its own layer's memory (soft biases on the logits, added as extra
            # query / key channels so that the fused attention kernel can be used)
            B, L, H, D = q.shape
            scale = D ** -0.5
            n_ent = len(R["ent_q"])
            qs, ks_ = [], []
            qs.append(q.new_full((B, L, H), 1.0 / scale))                    # the base layer's old versions: down for all
            ko = k.new_zeros(B, k.shape[1], H)
            if R["old_k"] is not None:
                ko[:, :S["n_sink"]] = R["old_k"].to(k.dtype)[None, :, None]
            if S["snap_block"]:                         # the pull-back block reads no sink ...
                ko[:, :S["n_sink"]] += -S["beta_old"]
                if R["n_ent_tok"] > 0:
                    # ... and no entity memory: they sit at the sink's time, so they come back into phase in the same block
                    ko[:, k.shape[1] - R["n_ent_tok"]:] += -S["beta_old"]
            if S["stale"]:                              # places a led thing has left: not read in the recent frames
                n_kv_ = k.shape[1] - R["n_ent_tok"]
                nwf = (n_kv_ - S["n_sink"]) // 1560
                first = S["t0"] + 3 - nwf
                for rec in S["stale"]:
                    for fi in range(nwf):
                        if first + fi < rec["until"]:
                            b0 = S["n_sink"] + fi * 1560
                            ko[:, b0:b0 + 1560] += (math.log(S["prob_eps"]) * rec["reg"].to(k.dtype))[None, :, None]
            ks_.append(ko)
            n_kv = k.shape[1] - R["n_ent_tok"]                                 # entity tokens sit at the end
            for j in range(n_ent):                                              # entity j: visible to its own region only
                qs.append((R["ent_q"][j].to(q.dtype) / scale)[None, :, None].expand(B, L, H))
                kj = k.new_zeros(B, k.shape[1], H)
                s0, s1 = R["ent_slices"][j]
                kj[:, n_kv + s0:n_kv + s1] = 1
                ks_.append(kj)
            E = len(qs)
            P = 32 - E
            q2 = torch.cat([q, torch.stack(qs, -1), q.new_zeros(B, L, H, P)], -1)
            k2 = torch.cat([k, torch.stack(ks_, -1), k.new_zeros(B, k.shape[1], H, P)], -1)
            v2 = torch.cat([v, v.new_zeros(B, v.shape[1], H, 32)], -1)
            return orig_attention(q2, k2, v2, softmax_scale=scale)[..., :D]
        return orig_attention(q, k, v, *a, **kw)
    CM.attention = attention_wrap
    for i, blk in enumerate(pipe.generator.model.blocks):
        blk.cross_attn._scope_layer = i
        blk.self_attn.register_forward_pre_hook(lambda m, inp, i=i: S.__setitem__("layer", i))


# ------------------------------------------------------------------ masks on the 30 x 52 token grid
def rope_shift(k, dt, dh, dw, freqs):
    """keys already rotated at (t, h, w) -> as if at (t + dt, h + dh, w + dw): one extra rotation per band"""
    B, N, H, D = k.shape
    c = D // 2
    fr = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    rot = lambda f, d: f[abs(d)] if d >= 0 else f[abs(d)].conj()
    kc = torch.view_as_complex(k.to(torch.float64).reshape(B, N, H, c, 2))
    rr = torch.cat([rot(fr[0], dt), rot(fr[1], dh), rot(fr[2], dw)]).to(k.device)
    return torch.view_as_real(kc * rr.view(1, 1, 1, c)).flatten(3).type_as(k)


def region_mask(rho, thr=0.3, dil=3):
    """rho [30, 52] cross-attention mass -> bool mask [30*52] (normalised, thresholded, dilated)"""
    r = rho.float()
    r = (r - r.mean()).clamp(min=0)
    r = r / (r.max() + 1e-8)
    m = (r > thr).float()[None, None]
    m = F.max_pool2d(m, dil, stride=1, padding=dil // 2)[0, 0] > 0
    return m.flatten()


def dilate(mask, k=3):
    return F.max_pool2d(mask.view(1, 1, 30, 52).float(), k, stride=1, padding=k // 2)[0, 0].flatten() > 0


def centroid(mask):
    idx = mask.view(30, 52).nonzero().float()
    return idx.mean(0) if len(idx) else None


def blobs(mask):
    """connected components of a 30x52 token mask -> list of flat bool masks"""
    from scipy import ndimage
    lab, n = ndimage.label(mask.view(30, 52).cpu().numpy())
    return [torch.from_numpy(lab == i + 1).flatten().to(mask.device) for i in range(n)]


def nearest_blob(mask, y, x):
    """the connected part of mask nearest to (y, x) (the copy that goes with the memory)"""
    bs = blobs(mask)
    if len(bs) <= 1:
        return mask
    d = [((centroid(b)[0] - y) ** 2 + (centroid(b)[1] - x) ** 2).item() for b in bs]
    return bs[min(range(len(d)), key=d.__getitem__)]


def shift_mask(m, dy, dx):
    """a token mask on the 30 x 52 grid translated by (dy, dx), clipped at the frame"""
    g = m.view(30, 52)
    o = torch.zeros_like(g)
    ys, yd = (slice(0, 30 - dy), slice(dy, 30)) if dy >= 0 else (slice(-dy, 30), slice(0, 30 + dy))
    xs, xd = (slice(0, 52 - dx), slice(dx, 52)) if dx >= 0 else (slice(-dx, 52), slice(0, 52 + dx))
    if abs(dy) < 30 and abs(dx) < 52:
        o[yd, xd] = g[ys, xs]
    return o.flatten()


def take_rho():
    """the accumulated scope map of the last forward pass (normalised to [0, 1]), or None"""
    if S["acc"] is None or S["n"] == 0:
        return None
    r = S["acc"] / S["n"]
    r = (r - r.mean()).clamp(min=0)
    r = r / (r.max() + 1e-8)
    S["acc"], S["n"] = None, 0
    return r


# ------------------------------------------------------------------ entity layers
def promote(pipe, var, m, nf=3):
    """an object of the opening scene that the program moves / removes: its tokens in the sink become a temporary entity
    (so its memory can follow it like a newcomer's), and the sink's version of it there is no longer read"""
    fs = pipe.frame_seq_length
    idx = m.nonzero().flatten()
    kk, vv = [], []
    for c in pipe.kv_cache1:
        kk.append(torch.cat([c["k"][:, f * fs:(f + 1) * fs][:, idx] for f in range(nf)], 1).clone())
        vv.append(torch.cat([c["v"][:, f * fs:(f + 1) * fs][:, idx] for f in range(nf)], 1).clone())
    en = dict(var=var, k=kk, v=vv, t=nf - 1, c0=centroid(m), region=m.clone(), nf=nf, area0=int(m.sum()), idx=idx.clone(),
              promoted=True)
    S["ents"].append(en)
    S["old_mask"] = m.clone() if S["old_mask"] is None else (S["old_mask"] | m)
    return en


def place_ents(pipe):
    """before a block: every live entity's K/V, placed at the sink's time (state, not motion: motion comes from the local
    window) and shifted to where the thing is now; plus the routing biases the patched attention reads"""
    old_k = (-S["beta_old"] * S["old_mask"].float()).repeat(3) if S["old_mask"] is not None else None
    if not S["ents"]:
        S["ent_k"] = S["ent_v"] = None
        S["route"] = dict(ent_q=[], ent_slices=[], n_ent_tok=0, old_k=old_k)
        return
    freqs = pipe.generator.model.freqs
    ks, vs = [[] for _ in S["ents"][0]["k"]], [[] for _ in S["ents"][0]["k"]]
    for en in S["ents"]:
        dh = dw = 0
        b = next((x for x in S["bind"] if x["var"] == en["var"]), None)
        if en["var"] not in S["nc_vars"]:
            b = None                                    # a changed object of the opening scene stays where it is
        ld = S["lead"].get(en["var"])
        if ld is not None and en["c0"] is not None:     # its memory is led: it goes where the thing should be now
            dh, dw = int(round(ld[1][0] - float(en["c0"][0]))), int(round(ld[1][1] - float(en["c0"][1])))
        elif b is not None and en["c0"] is not None:    # a newcomer: to where its words attend now
            c1 = centroid(b["region"])
            if c1 is not None:
                dh, dw = int(round(float(c1[0] - en["c0"][0]))), int(round(float(c1[1] - en["c0"][1])))
        dt = (en.get("nf", 1) - 1) - en["t"]            # to the sink's time
        en["shift"] = (dt, dh, dw)
        for i in range(len(en["k"])):
            ks[i].append(rope_shift(en["k"][i], dt, dh, dw, freqs))
            vs[i].append(en["v"][i])
    S["ent_k"] = [torch.cat(x, 1) for x in ks]
    S["ent_v"] = [torch.cat(x, 1) for x in vs]
    ent_q, slices, off = [], [], 0
    for en in S["ents"]:
        b = next((x for x in S["bind"] if x["var"] == en["var"]), None)
        reg = b["region"] if (b is not None and en["var"] in S["nc_vars"]) else en["region"]
        if S["lead"].get(en["var"]) is not None:
            reg = S["lead"][en["var"]][0]
        own = dilate(reg, 5).repeat(3)                  # its region (+2 tokens), for the block's 3 latent frames
        if en["var"] in S["releasing"]:
            own = torch.zeros_like(own)                 # moving under the plan / out of view: kept, not read
        ent_q.append(torch.where(own, torch.full_like(own, S["ent_gamma"], dtype=torch.float32),
                                 torch.full_like(own, -S["beta_ent"], dtype=torch.float32)))
        n = en["k"][0].shape[1]
        slices.append((off, off + n))
        off += n
    S["route"] = dict(ent_q=ent_q, ent_slices=slices, n_ent_tok=off, old_k=old_k)


def owned_elsewhere(e):
    """the places other things' memory owns now (each layer's current region; a newcomer's binding region), except the things
    this command acts on"""
    mine = {o[1] for o in e["ops"] if o[0] in ("create", "set", "act", "move", "del")}
    out = torch.zeros(1560, dtype=torch.bool, device="cuda")
    for en_ in S.get("ents", []):
        if en_["var"] in mine or en_["var"] in S.get("offscreen", set()):
            continue
        b_ = next((x for x in S["bind"] if x["var"] == en_["var"]), None)
        reg = b_["region"] if (b_ is not None and b_.get("region") is not None and en_["var"] in S["nc_vars"]) else en_.get("region")
        if reg is not None:
            out |= reg.flatten().bool().to(out.device)
    return out


def layered_commit(pipe, e, a, t_end, rho, fs):
    """a verified newcomer / move / removal becomes - or updates - an entity layer: its own K/V (newest latents, its region,
    every layer), its words, its region. A changed / removed object of the opening scene also marks the base layer's old
    version there as no longer valid. Global changes: text only."""
    if e["cls"] == "global" or e["scope"] is None or float(e["scope"].max() - e["scope"].min()) < 1e-6:
        e["region_frac"] = 0.0
        return
    m = e["scope"]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8) > a.region_thr
    m = (F.max_pool2d(m[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0).flatten()       # where it acted
    cap = region_mask(rho.view(3, 30, 52)[2]) if rho is not None else m                         # where it is now
    if cap.sum() < 4:
        cap = m
    oe_ = owned_elsewhere(e).to(cap.device)              # one owner per place: not where other things' memory is
    if int((cap.bool() & ~oe_).sum()) >= 4:
        e["owner_cut"] = int((cap.bool() & oe_).sum())
        cap = cap.bool() & ~oe_
        m = m.bool() & ~oe_.to(m.device)
    e["region_frac"] = round(float(cap.float().mean()), 3)
    idx = cap.nonzero().flatten()
    kk, vv = [], []
    nf = a.ent_frames                                   # a layer's memory spans as many latents as the base layer's (3)
    for c in pipe.kv_cache1:
        le = int(c["local_end_index"].item())
        kk.append(torch.cat([c["k"][:, le - (f + 1) * fs:le - f * fs][:, idx] for f in range(nf - 1, -1, -1)], 1).clone())
        vv.append(torch.cat([c["v"][:, le - (f + 1) * fs:le - f * fs][:, idx] for f in range(nf - 1, -1, -1)], 1).clone())
    created = [o for o in e["ops"] if o[0] == "create"]
    gone = {o[1] for o in e["ops"] if o[0] == "del"}
    touched = {o[1] for o in e["ops"] if o[0] in ("set", "act", "move")}
    for o in created:
        S["nc_vars"].add(o[1])
    for v_ in gone & S["nc_vars"]:                      # a newcomer leaves: its layer goes (the base under it is fine)
        S["offscreen"].add(v_)
        S["bind"] = [x for x in S["bind"] if x["var"] != v_]
    if created:
        var, desc = created[0][1], created[0][2]
    elif touched - gone:
        var = sorted(touched - gone)[0]
        desc = e.get("subject") or var.replace("_", " ")
    elif gone - S["nc_vars"]:
        var, desc = sorted(gone - S["nc_vars"])[0] + "#gone", None          # what is there now, without the object
    else:
        return
    if var.split("#")[0] not in S["nc_vars"]:
        S["old_mask"] = m.clone() if S["old_mask"] is None else (S["old_mask"] | m)
    en = next((x for x in S["ents"] if x["var"] == var), None)
    where_only = (not created and any(o[0] == "move" and o[1] == var for o in e["ops"])
                  and not any(o[0] == "set" and o[1] == var for o in e["ops"]))       # the code says: only WHERE changed
    if en is not None and where_only:
        # the code changed only WHERE it is: same individual, same look - its layer keeps its K/V (still rotated from where
        # it was captured) and only its place moves (the binding region is the new place)
        b = next((x for x in S["bind"] if x["var"] == var), None)
        en["region"] = cap.clone()
        if b is not None:
            b["region"] = cap.clone()
        e["layer"] = var + "@moved"
        return
    if en is None:
        S["ents"].append(dict(var=var, k=kk, v=vv, t=t_end - 1, c0=centroid(cap), region=cap.clone(), nf=nf,
                              area0=int(cap.sum()), idx=idx.clone()))
    else:
        en.update(k=kk, v=vv, t=t_end - 1, c0=centroid(cap), region=cap.clone(), nf=nf, area0=int(cap.sum()), idx=idx.clone())
    if desc:
        b = next((x for x in S["bind"] if x["var"] == var), None)
        if b is None:
            S["bind"].append(dict(var=var, desc=desc, region=cap.clone()))
        else:
            b["region"] = cap.clone()
    e["layer"] = var


# ------------------------------------------------------------------ base layer
def commit_region(pipe, e, a):
    """a verified change of an opening object: the sink takes the newest block inside the command's accumulated scope only
    (rho > region_thr, dilated by one token); a world.* command (constant scope) writes the whole block"""
    fs = pipe.frame_seq_length
    keep = [(c["k"][:, :3 * fs].clone(), c["v"][:, :3 * fs].clone()) for c in pipe.kv_cache1]
    for c in pipe.kv_cache1:                            # the newest 3 latents sit right before local_end_index
        le = int(c["local_end_index"].item())
        c["k"][:, :3 * fs] = c["k"][:, le - 3 * fs:le].clone()
        c["v"][:, :3 * fs] = c["v"][:, le - 3 * fs:le].clone()
    m = e["scope"]
    if m is None or float(m.max() - m.min()) < 1e-6:
        e["region_frac"] = 1.0
        return
    m = (m - m.min()) / (m.max() - m.min() + 1e-8) > a.region_thr
    m = F.max_pool2d(m[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0
    oe_ = owned_elsewhere(e).view(30, 52).to(m.device)  # one owner per place: not where other things' memory is
    if int((m & ~oe_).sum()) >= 4:
        e["owner_cut"] = int((m & oe_).sum())
        m = m & ~oe_
    e["region_frac"] = round(float(m.float().mean()), 3)
    out_tok = (~m).flatten().nonzero().flatten()        # outside the scope: the old sink comes back
    for (k0, v0), c in zip(keep, pipe.kv_cache1):
        for f in range(3):
            idx = f * fs + out_tok
            c["k"][:, idx] = k0[:, idx]
            c["v"][:, idx] = v0[:, idx]
