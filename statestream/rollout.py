"""The interactive rollout: LongLive generates block by block (3 latents) while the agent keeps the world program's two views
in sync - the text view (scene description + the running step's sentence) and the memory view (memory.py) - and writes the
memory only for what it has seen happen. The agent looks at the video's own frames (vlm.frame).

Per command (from the compiled program, the effect plan and the step plan, see agent/):
  1. its steps run in order; a drawn step's sentence is shown for its planned time, then the agent checks the step's guard
     on the newest frame every block; the command's own result counts once seen K times in a row (an arrival: once), a
     waiting step (a condition) holds until its guard is seen K times in a row;
  2. the questions that count as evidence are chosen on the frame before the command (evidence.py): a newcomer is checked by
     existence ("Is there a ...?" -> yes), a departure / removal by absence (-> no);
  3. when the last step is seen, the result is committed: an opening object's change is written into the sink inside the
     command's scope, a newcomer / move / removal becomes an entity layer (never over places other things own), and the
     scene description is rewritten; every sentence the generator reads must agree with the program (text.py);
  4. a result not seen within 8.25 s gets a second look (the program's checks on earlier frames); if still not seen the
     command is reported unverified, keeps its text, and is committed later when it shows up;
  5. a thing that moves or leaves has its memory led one step ahead of where it is, out through the nearer side when it
     leaves, and its action sentence is read only along that path;
  6. while the program holds a single newcomer, a block that draws it twice is drawn again from fresh noise (snapshot.py).
"""
import copy
import math
import re

import torch
import torch.nn.functional as F

from . import snapshot
from .evidence import evidence_select
from .memory import (S, blobs, centroid, commit_region, layered_commit, nearest_blob, place_ents, promote, set_sink_size,
                     shift_mask, take_rho)
from .text import TEXTLOG, find, groups, prompt_agree, rewrite_scene, state_facts, state_sentence, tok_ids
from .vlm import K, THR, frame, p_checks, view_reset
from .vlm import video as view_video

PLANS2 = {}       # "<script id>/<k>" -> the agent's effect plan (agent/plan_effects.py)
PLANS4 = {}       # "<script id>/<k>" -> the agent's step plan (agent/plan_steps.py)
OPENING = {}      # script id -> the agent's program for the opening scene


@torch.no_grad()
def rollout(pipe, a, s, AG, seed, n_lat):
    """one interactive video: the script's commands arrive at their times; returns (video [1, T, 3, H, W] in [0, 1], the event
    log, the text / layer logs, the prompt of every block)"""
    new_vars = {o[1] for kk in AG.get(s["id"], {}) for o in AG[s["id"]][kk]["ops"] if o[0] == "create"}   # not in the opening scene
    tok = pipe.text_encoder.tokenizer
    fs = pipe.frame_seq_length
    scene0 = s["scene"].strip()
    st = dict(scene=scene0, rewrites=[], nc={}, nc_from={})         # nc: var -> (sentence, latent until which it stays in the text)
    ev = []
    for k, e in enumerate(s["events"]):
        c = AG[s["id"]][k]
        on = int(round(e["t"] * 4))
        lasting = c["cls"] != "transient" and bool(c["checks"])
        hold = 16 if c['cls'] != 'transient' else 12
        leave_min = None
        created_desc = {o[1]: o[2] for kk in range(k) for o in AG[s["id"]][kk]["ops"] if o[0] == "create"}
        p2 = PLANS2.get(f"{s['id']}/{k}")
        p4 = PLANS4.get(f"{s['id']}/{k}")
        if p4 and p4["steps"]:
            # step plan: cause -> effect steps, each started once the previous result is seen (every command, also one-step
            # ones). What moves comes from the program: the variables a step acts on that the code creates, moves or removes.
            movers_ = {o[1] for o in c["ops"] if o[0] in ("create", "move", "del")}
            first_ = next((st_["sentence"] for st_ in p4["steps"] if st_["sentence"].strip()), "")
            p2 = dict(sentence=first_, moves=[v_ for v_ in p4['moves'] if v_ in movers_], after=p4['after'], duration=sum((st_['duration'] for st_ in p4['steps'])), done=p4['steps'][-1]['guard'])
            p2_old_ = PLANS2.get(f"{s['id']}/{k}")
            if p2_old_:  # the effect plan's "after", movers and done question; its sentence for a one-step command
                p2["after"], p2["moves"] = p2_old_["after"], p2_old_["moves"]
                p2["done"] = p2_old_.get("done")    # leading reads the effect plan's done question (who leaves)
                if len(p4['steps']) == 1:
                    p4 = dict(p4, steps=[dict(p4["steps"][0], sentence=p2_old_["sentence"])])
                    p2["sentence"] = p2_old_["sentence"]
                    if p2_old_.get('done'):
                        # the check matches the sentence: the effect plan's own "done" question about what it asked to be
                        # drawn (the step guard can ask about consequences the generator never draws -> held to the cap)
                        p4["steps"][0]["guard"] = dict(p2_old_["done"])
        else:
            p4 = None
        p2_moves, p2_after, p2_done = set(), {}, None
        if p2:                                          # the agent's effect plan of this interaction (agent/plan_effects.py)
            gone_ = {o[1] for o in c["ops"] if o[0] == "del"}
            p2_moves = set(p2["moves"])
            p2_after = {v_: t_ for v_, t_ in p2["after"].items() if v_ not in gone_}
            hold = max(3, int(round(p2["duration"] * 4 / 3)) * 3)
            created_here = {o[1] for o in c["ops"] if o[0] == "create"}
            moved_existing = {o[1] for o in c["ops"] if o[0] in ("move", "del")} - created_here
            # wait for the agent to see it done only when something that is already there moves or leaves; an arrival
            # hands over at the planned duration (holding "a crow flies down" longer keeps adding crows)
            p2_done = p2['done'] if p2_moves and moved_existing else None
            leave_min = None
            if p2_done:                                 # hand over once the agent sees it done (at most 8.25 s)
                leave_min, hold = hold, max(hold, 33)
        ev.append(dict(k=k, on=on, off=on + hold, cmd=e["cmd"].strip(), cls=c["cls"], leave_min=leave_min,
                       p2_sentence=p2["sentence"] if p2 else None, p2_moves=p2_moves, p2_after=p2_after, p2_done=p2_done,
                       leave_desc=[], delay=hold if p2 else None,
                       subject=c.get("subject"), checks=c["checks"] if lasting else [], lasting=lasting, status="pending",
                       trace=[], scope=None, commit=None, ops=c["ops"]))
        if p4:
            ev[-1].update(steps=copy.deepcopy(p4["steps"]), step_i=0, step_on=on, step_log=[], off=on + 44, delay=44, leave_min=None, p2_done=p2_done)
            # the steps decide the hand-over, but leading still needs to know which planned movers LEAVE the view (the
            # effect plan's done question "is there a ...? no")
            ev[-1].update(off=1000000, delay=sum((max(3, int(round(st_['duration'] * 4 / 3)) * 3) for st_ in p4['steps'])))
            created_now_ = {o[1] for o in c["ops"] if o[0] == "create"}
            ev[-1]['moves_existing'] = bool(set(p2['moves']) & {o[1] for o in c['ops'] if o[0] in ('move', 'del')} - created_now_)
            ev[-1]['arrives'] = bool(created_now_)  # the command brings something new into view
            if created_now_ and (not {o[1] for o in c['ops'] if o[0] == 'del'} - created_now_):
                # what the program creates is checked by its existence ("Is there <it>?" -> yes), not by a pose or a place:
                # a newcomer drawn elsewhere has still arrived (waiting for "next to the mug" while the hamster sits on the
                # laptop makes the generator draw a second one)
                def _qe(d_):
                    d_ = d_.strip()
                    art_ = "" if d_.lower().startswith(("a ", "an ", "the ", "some ")) else ("an " if d_[:1].lower() in "aeiou" else "a ")
                    return f"Is there {art_}{d_} in the image?"
                cd_ = {o[1]: o[2] for o in c["ops"] if o[0] == "create" and len(o) > 2}
                qs_ = [dict(q=_qe(cd_.get(v_, v_.replace("_", " "))), a="yes") for v_ in sorted(created_now_)]
                if ev[-1]['lasting']:
                    ev[-1]['checks'] = qs_
                ev[-1]['steps'][-1]['guard'] = dict(question=qs_[0]['q'], answer='yes')
                ev[-1]['absence'] = True
                ev[-1]['evid_vars'] = ['create', [(v_, cd_.get(v_, v_.replace('_', ' '))) for v_ in sorted(created_now_)]]
            gone_ = {o[1] for o in c["ops"] if o[0] == "del"} - created_now_
            if gone_:
                descs_ = {o[1]: o[2] for o in OPENING.get(s["id"], {}).get("ops", []) if o[0] == "create" and len(o) > 2}
                descs_.update(created_desc)
                def _q(d_):
                    d_ = d_.strip()
                    art_ = "" if d_.lower().startswith(("a ", "an ", "the ", "some ")) else ("an " if d_[:1].lower() in "aeiou" else "a ")
                    return f"Is there {art_}{d_} anywhere in the image?"
                qs_ = [dict(q=_q(descs_.get(v_, v_.replace("_", " "))), a="no") for v_ in sorted(gone_)]
                if ev[-1]['lasting']:
                    ev[-1]['checks'] = qs_
                ev[-1]['steps'][-1]['guard'] = dict(question=qs_[0]['q'], answer='no')
                ev[-1]['absence'] = True
                ev[-1]['evid_vars'] = ['del', [(v_, descs_.get(v_, v_.replace('_', ' '))) for v_ in sorted(gone_)]]
            leaves_ = bool({o[1] for o in c["ops"] if o[0] == "del"} - created_now_) or bool(
                p2_done and p2_done.get("answer") == "no")
            ev[-1]['leaves'] = leaves_
            if leaves_:
                ev[-1]['moves_existing'] = p2_done is not None


    def waiting(e):                                     # a step that only waits for its condition (nothing is shown)
        return bool(e.get("steps")) and e["status"] == "pending" and not e["steps"][min(e["step_i"], len(e["steps"]) - 1)]["sentence"].strip()

    def text_at(f0):
        act = [e for e in ev if e["on"] <= f0 < e["off"] and not waiting(e)]

        def after_text(e):
            return " ".join(e.get("p2_after", {}).values())

        def cmd_text(e, f0):                           # the plan's sentence for this phase, else the command
            if e['status'] == 'pending' and (not e.get('leaves')):
                # (a departure's sentence stays until the agent sees it gone or the 8.25 s cap; its "after" would no longer
                # mention the thing, so cutting it at the planned time leaves nothing that moves it out)
                # an action sentence ("... walks in", "... flies away") is shown for its planned time only; while the agent
                # still waits to see the result, the text says how things are afterwards (the plan's "after" sentences)
                if e.get("steps"):
                    last_i = len(e["steps"]) - 1
                    cur_ = e["steps"][min(e["step_i"], last_i)]
                    dur_ = max(3, int(round(cur_["duration"] * 4 / 3)) * 3)
                    over_ = e["step_i"] >= last_i and cur_["sentence"].strip() and f0 - e["step_on"] >= dur_
                else:
                    plan_ = e.get("leave_min") or e.get("delay")
                    over_ = bool(plan_) and e.get("p2_sentence") and f0 - e["on"] >= plan_
                if over_:
                    return after_text(e)
            if e.get("steps"):                         # the current step of the causal chain
                return e["steps"][min(e["step_i"], len(e["steps"]) - 1)]["sentence"]
            if e.get("p2_sentence"):
                return e["p2_sentence"]
            return e["cmd"]
        cmd = " ".join(cmd_text(e, f0) for e in act)
        extra = [x for v_, (x, until) in st["nc"].items() if st["nc_from"].get(v_, 0) <= f0 < until]
        sc = " ".join([st["scene"]] + extra)
        return sc, cmd, act

    def text_update(e, t_end):
        """the program's text view after the event: scene rewrite + newcomer sentences"""
        lasting = [o for o in e["ops"] if o[0] not in ("act", "verify", "name")]
        # a newcomer stays out of the base description: it has its own sentence (below) and its own memory layer
        st.setdefault("nc_vars", set()).update(o[1] for o in e["ops"] if o[0] == "create")
        lasting = [o for o in lasting if o[1] not in st["nc_vars"]]
        if lasting:
            lines = [f"{o[0]} {o[1]} {o[2]}".strip() for o in lasting if o[0] != "create"]
            TEXTLOG[0] = None
            new = rewrite_scene(st["scene"], e["cmd"], lines, None)
            st["rewrites"].append(dict(event=e["k"], latent=t_end, old=st["scene"], new=new, cmd=e["cmd"], lines=lines, new_obj=None,
                                       text_check=TEXTLOG[0]))
            st["scene"] = new
        # the newcomer's own sentence stays in the text (and its memory layer keeps it); a verified change / move of it
        # starts a new sentence
        for o in e["ops"]:
            if o[0] == "del":
                st["nc"].pop(o[1], None)
        objs = ({o[1]: o[2] for o in e["ops"] if o[0] == "create"} if e["cls"] == "create" else
                {o[1]: o[1].replace("_", " ") for o in e["ops"] if o[0] in ("act", "set", "move") and o[1] in st["nc"]})
        for v_, d_ in objs.items():
            sen = e.get("p2_after", {}).get(v_) or state_sentence(d_, e["cmd"])
            if sen:
                st["nc"][v_] = (sen, math.inf)
                st["nc_from"][v_] = e["on"] + (e["leave_min"] or e["delay"] or 0) if e.get("p2_sentence") else 0
                st["rewrites"].append(dict(event=e["k"], latent=t_end, newcomer=v_, sentence=sen))
                b_ = next((x for x in S["bind"] if x["var"] == v_), None)
                if b_ is not None:
                    b_["sentence"] = sen

    set_sink_size(pipe, 3)
    S.update(bind=[], bind_cur=[], ents=[], ent_k=None, ent_v=None, stale=[], offscreen=set(), t0=0, prob_eps=a.route_eps,
             releasing=set(), route=None, old_mask=None, nc_vars=set(), lead={}, beta_old=a.beta_old, beta_ent=a.beta_ent,
             ent_gamma=a.ent_gamma)
    view_reset(pipe)
    torch.manual_seed(seed)
    noise = torch.randn([1, n_lat, 16, 60, 104], device="cuda", dtype=torch.bfloat16)
    out = torch.zeros_like(noise)
    b = 1
    pipe._initialize_kv_cache(b, dtype=noise.dtype, device=noise.device,
                              kv_cache_size_override=pipe.args.model_kwargs.local_attn_size * fs)
    pipe._initialize_crossattn_cache(batch_size=b, dtype=noise.dtype, device=noise.device)
    pipe.generator.model.local_attn_size = pipe.local_attn_size
    pipe._set_all_modules_max_attention_size(pipe.local_attn_size)
    cur, cond, texts = None, None, []
    rho, rho_cmd = None, None
    T0 = [0]
    dup = None                                          # the state before the current block while a single newcomer is in play

    def blocks():                                       # (a re-draw sets T0 back by one block)
        while T0[0] < n_lat:
            yield T0[0]
            T0[0] += 3

    for t0 in blocks():
        if t0 > 0:
            # every single newcomer the program holds - arriving now, or written and still in the scene: the state before
            # this block is kept, so a block that draws it twice can be drawn again from fresh noise
            arr_ = [e_ for e_ in ev if e_["status"] == "pending" and e_["cls"] == "create" and e_["on"] <= t0
                    and any(o[0] == "create" for o in e_["ops"])]
            live_ = [e_ for e_ in ev if e_["status"] == "done" and e_["cls"] == "create" and any(o[0] == "create" for o in e_["ops"])
                     and next(o[1] for o in e_["ops"] if o[0] == "create") in S["nc_vars"]
                     and next(o[1] for o in e_["ops"] if o[0] == "create") not in S.get("offscreen", set())]
            arr_ = arr_ + [e_ for e_ in live_ if e_ not in arr_]
            if arr_ and (dup is None or dup["t0"] != t0):
                dup = dict(t0=t0, ks=[e_["k"] for e_ in arr_], k=arr_[0]["k"],
                           state=snapshot.take(pipe, out, ev, st, texts, cur, cond, rho, rho_cmd))
            elif not arr_:
                dup = None
        for e in ev:
            if (e["lasting"] and not e.get("txt_done") and e["on"] <= t0 and not waiting(e)
                    and not (e.get("steps") and len(e["steps"]) >= 2 and e["step_i"] < len(e["steps"]))):
                text_update(e, t0)                  # (the program's result text only once every step is seen)
                e["txt_done"] = True
        sc, cmd, act = text_at(t0)
        S["lead"] = {}
        rho_ok = rho is not None and cmd == rho_cmd and rho.numel() == 3 * fs
        cur_rho = None
        if rho_ok:
            r_ = rho.view(3, 30, 52).float().mean(0)
            cur_rho = ((r_ - r_.min()) / (r_.max() - r_.min() + 1e-8) > a.region_thr).flatten()
        for e_ in act:
            if e_["status"] != "pending" or not e_.get("p2_moves"):
                continue
            leaving_ = {o[1] for o in e_["ops"] if o[0] == "del"} | (set(e_.get("p2_moves", ())) if e_.get("p2_done") and
                                                                      e_["p2_done"].get("answer") == "no" else set())
            e_["_leaving"] = leaving_
            for v_ in sorted(e_["p2_moves"]):
                en_ = next((x for x in S["ents"] if x["var"] == v_), None)
                if en_ is None and v_ not in new_vars and (cur_rho is not None) and (int(cur_rho.sum()) >= 4):
                    pm_ = cur_rho
                    r_ = rho.view(3, 30, 52).float().mean(0)
                    lo_ = ((r_ - r_.min()) / (r_.max() - r_.min() + 1e-8) > a.release_lo).flatten()
                    pm_ = torch.zeros_like(cur_rho)
                    for b__ in blobs(lo_):
                        if (b__ & cur_rho).any():
                            pm_ = pm_ | b__
                    en_ = promote(pipe, v_, F.max_pool2d(pm_.view(1, 1, 30, 52).float(), 3, stride=1, padding=1)[0, 0].flatten() > 0)
                    e_.setdefault("_promoted", []).append(v_)
                if en_ is None or en_["c0"] is None:
                    continue
                b_ = next((x for x in S["bind"] if x["var"] == v_), None)
                L = e_.setdefault("_imp", {}).get(v_)
                # where it is now: attention-weighted centre of its words' map, searched near where it was (robust to a
                # second object its words also attend to), smoothed; velocity smoothed and capped
                c_now = None
                if rho_ok:
                    wmap = rho.view(3, 30, 52).float().mean(0)
                    wmap = ((wmap - wmap.min()) / (wmap.max() - wmap.min() + 1e-8)).clamp(min=0)
                    wmap = wmap * (wmap > a.region_thr)
                    yy, xx = torch.meshgrid(torch.arange(30, device=wmap.device).float(), torch.arange(52, device=wmap.device).float(), indexing="ij")
                    ref = L["prev"] if (L is not None and L["prev"] is not None) else (float(en_["c0"][0]), float(en_["c0"][1]))
                    near = (yy - ref[0]) ** 2 + (xx - ref[1]) ** 2 <= 144
                    wn = wmap * near
                    wsel = wn if float(wn.sum()) > 1e-3 else wmap
                    if float(wsel.sum()) > 1e-3:
                        c_now = (float((wsel * yy).sum() / wsel.sum()), float((wsel * xx).sum() / wsel.sum()))
                elif b_ is not None and centroid(b_["region"]) is not None:
                    cc = centroid(b_["region"])
                    c_now = (float(cc[0]), float(cc[1]))
                if L is None:
                    c0_ = c_now if c_now is not None else (float(en_["c0"][0]), float(en_["c0"][1]))
                    L = dict(r0=en_["region"].clone(), c=c0_, prev=None, out=False, dir=(0.0, 0.0), v=(0.0, 0.0), n=0)
                L["n"] += 1
                if c_now is not None and not L["out"]:
                    if L["prev"] is not None:
                        cy, cx = 0.5 * L["prev"][0] + 0.5 * c_now[0], 0.5 * L["prev"][1] + 0.5 * c_now[1]
                        vy = 0.6 * L["v"][0] + 0.4 * (cy - L["prev"][0])
                        vx = 0.6 * L["v"][1] + 0.4 * (cx - L["prev"][1])
                    else:
                        cy, cx = c_now
                        vy = vx = 0.0
                    n_ = (vy * vy + vx * vx) ** 0.5
                    if n_ > 6.0:
                        vy, vx = vy * 6.0 / n_, vx * 6.0 / n_
                    L["prev"], L["v"] = (cy, cx), (vy, vx)
                else:
                    cy, cx = L["c"]
                    vy, vx = L["dir"][0] * a.lead_step, L["dir"][1] * a.lead_step
                sp = (vy * vy + vx * vx) ** 0.5
                if sp >= 0.7:                        # its own motion
                    dy, dx = vy / sp, vx / sp
                elif v_ in leaving_ and L["n"] <= 2:  # about to leave, not moving yet: give the generator two blocks to start
                    dy = dx = 0.0
                elif v_ in leaving_:                 # ... still not moving: out through the nearer side of the frame
                    dy, dx = 0.0, (1.0 if cx - 25.5 >= 0 else -1.0)
                else:
                    dy = dx = 0.0
                step = max(a.lead_step, 1.5 * sp) if ((dy or dx) and (v_ in leaving_ or sp >= 0.7)) else 0.0
                ny, nx = cy + dy * step, cx + dx * step     # one step ahead of where it actually is
                if v_ in leaving_ and (dy or dx):
                    # open loop: once it has a way out (its own motion, else outward), its memory keeps going that way at a
                    # fixed speed, wherever the frame shows it
                    if L.get("odir") is None:
                        L["odir"], L["oc"] = (dy, dx), (cy, cx)
                    sp_open_ = a.lead_speed
                    ny = L["oc"][0] + L["odir"][0] * sp_open_
                    nx = L["oc"][1] + L["odir"][1] * sp_open_
                    if a.leash > 0 and c_now is not None and not L["out"]:
                        D_ = max(4.0, a.leash * float(L["r0"].sum()) ** 0.5)       # about its own size
                        ahead = (ny - cy) * L["odir"][0] + (nx - cx) * L["odir"][1]
                        if ahead > D_:                # it lags: the memory waits D ahead of it and keeps pulling
                            ny, nx = cy + L["odir"][0] * D_, cx + L["odir"][1] * D_
                    L["oc"] = (ny, nx)
                L["c"], L["dir"] = (ny, nx), (dy, dx)
                if v_ in leaving_ and not (0 <= ny < 30 and 0 <= nx < 52):
                    L["out"] = True
                e_["_imp"][v_] = L
                lm = shift_mask(L["r0"], int(round(ny - float(en_["c0"][0]))), int(round(nx - float(en_["c0"][1]))))
                if b_ is not None and b_.get("region") is not None and not L.get("out"):
                    L["cur"] = b_["region"].clone()
                elif en_.get("promoted"):
                    L["cur"] = en_["region"].clone()
                here_, ref_ = None, None
                if b_ is not None and L.get("cur") is not None and L["cur"].any():
                    here_, ref_ = L["cur"], (L.get("c_prev") or (cy, cx))   # its words' map: the part near its memory
                elif cur_rho is not None and cur_rho.any() and c_now is not None:
                    here_, ref_ = cur_rho, (cy, cx)                         # the command's map: the part where it is
                if here_ is not None:
                    here_ = nearest_blob(here_, ref_[0], ref_[1])
                    L["trail"] = (L["trail"] | here_) if L.get("trail") is not None else (L["r0"] | here_)
                    keep_ = F.max_pool2d((here_ | lm).view(1, 1, 30, 52).float(), 3, stride=1, padding=1)[0, 0].flatten() > 0
                    behind_ = L["trail"] & ~keep_
                    if L.get("stale_rec") is None:
                        L["stale_rec"] = dict(reg=behind_, until=t0)
                        S["stale"].append(L["stale_rec"])
                    else:
                        L["stale_rec"]["reg"], L["stale_rec"]["until"] = behind_, t0
                        if not any(r_ is L["stale_rec"] for r_ in S["stale"]):
                            S["stale"].append(L["stale_rec"])
                    st.setdefault("plan_log", []).append(dict(t0=t0, k=e_["k"], behind=v_, n=int(behind_.sum())))
                L["c_prev"] = (ny, nx)
                for x_ in S["bind"]:                 # one owner per place: not where another thing is now
                    if x_["var"] != v_ and x_.get("region") is not None:
                        lm = lm & ~x_["region"]
                for vv_, (m_, _) in S["lead"].items():
                    if vv_ != v_:
                        lm = lm & ~m_
                S["lead"][v_] = (lm, (ny, nx))
                if b_ is not None and lm.any():
                    b_["region"] = lm.clone()
                st.setdefault("plan_log", []).append(dict(t0=t0, k=e_["k"], imp=v_, c=[round(ny, 1), round(nx, 1)], n=int(lm.sum()),
                                                          seen=c_now is not None, sp=round(sp, 2), out=L["out"]))
        run_ = {e_["k"] for e_ in act if e_["status"] == "pending"}
        tch_ = {o[1] for e_ in act if e_["status"] == "pending" for o in e_["ops"] if o[0] in ("set", "act", "move", "del", "world")}
        if cmd:
            cmd = prompt_agree(cmd, state_facts(st, run_, tch_, min((e_["k"] for e_ in act), default=-1)), st)
        for v_, val_ in list(st["nc"].items()):            # a newcomer's sentence too (written when it arrived)
            if val_[0] and val_[0] in sc:
                facts_ = state_facts(st, run_, tch_, max((r_["event"] for r_ in st["rewrites"] if r_.get("newcomer") == v_), default=-1))
                y_ = prompt_agree(val_[0], facts_, st)
                if y_ != val_[0]:
                    sc = " ".join(sc.replace(val_[0], y_).split())
                    st["nc"][v_] = (y_,) + tuple(val_[1:])
        text = " ".join(x for x in (sc, cmd) if x)
        if text != cur:
            cond = pipe.text_encoder(text_prompts=[text])
            S["on"] = False
            if cur is not None:                         # LongLive's re-cache at a prompt switch
                pipe._recache_after_switch(out, t0, cond)
            cur = text
        texts.append(text)
        sub = act[0]["subject"] if len(act) == 1 else None
        _, sub_idx = groups(tok, sc, cmd, sub) if cmd else ([], [])
        glob = len(act) == 1 and act[0]["cls"] == "global"
        if cmd != rho_cmd:
            rho, rho_cmd = None, cmd
        if glob:                                    # a world.* command acts everywhere: scope = the whole frame
            rho, sub_idx = torch.ones(3 * fs, device="cuda"), []
        # LongLive's pull-back block: at latents 132 / 201 the queries' time RoPE comes back into phase with the
        # absolute-position sink and the picture snaps back to the opening (sink attention share 0.12 -> 0.20 for that one
        # block; cf. LoL, arXiv 2601.16914). In that block the sink and the entity memories are not read (memory.install).
        S["snap_block"] = t0 in (132, 201)
        S["bind_beta"] = a.bind_beta
        S["bind_cur"] = []
        moving = {o[1] for e_ in act for o in e_["ops"] if o[0] in ("act", "set", "move") and e_["cls"] != "create"}
        if a.bind_beta > 0 and S["bind"]:
            full = tok_ids(tok, text)
            for en in S["bind"]:
                def span(words, singles=True):
                    for w in [words] + (words.split()[::-1] if singles else [words.rstrip(".")]):
                        ws = tok_ids(tok, w)
                        st_ = find(full, ws) if ws else -1
                        if st_ >= 0:
                            return torch.arange(st_, st_ + len(ws), device="cuda")
                    return None
                if en.get("sentence"):                  # a layer's own sentence: routed whole, tracked by its object words
                    ridx = span(en["sentence"], singles=False)
                    tidx = span(en["desc"]) if ridx is not None else None
                    if ridx is not None and tidx is not None:
                        S["bind_cur"].append(dict(idx=ridx, tidx=tidx, region=en["region"], store=en, acc=None, n=0,
                                                  free=en["var"] in moving))
                    continue
                ridx = span(en["desc"])
                if ridx is not None:
                    S["bind_cur"].append(dict(idx=ridx, region=en["region"], store=en, acc=None, n=0, free=en["var"] in moving))
        if a.bind_beta > 0:
            # its action sentence is read where it is and where its memory is led (the path comes from the memory, not the VLM)
            full_ = tok_ids(tok, text)
            for e_ in act:
                if e_["status"] != "pending" or not e_.get("_imp") or not e_.get("p2_sentence"):
                    continue
                reg_ = None
                for v_, L_ in e_["_imp"].items():
                    if v_ not in e_.get("_leaving", ()):
                        continue                         # only a leaving thing's sentence is confined to its path
                    m_ = S["lead"].get(v_, (None, None))[0]
                    for part in (m_, L_.get("cur")):
                        if part is not None:
                            reg_ = part.clone() if reg_ is None else (reg_ | part)
                if reg_ is None or int(reg_.sum()) < 4:
                    continue
                reg_ = F.max_pool2d(reg_.view(1, 1, 30, 52).float(), 3, stride=1, padding=1)[0, 0].flatten() > 0
                sen_ = e_["p2_sentence"].rstrip(".")
                for cand in (sen_, " ".join(sen_.split()[:6])):
                    ws_ = tok_ids(tok, cand)
                    p_ = find(full_, ws_) if ws_ else -1
                    if p_ >= 0:
                        n_ = len(tok_ids(tok, sen_)) if cand != sen_ else len(ws_)
                        S["bind_cur"].append(dict(idx=torch.arange(p_, p_ + n_, device="cuda"), region=reg_, store={}, acc=None,
                                                  n=0, free=False))
                        break
        # what the agent's plan moves is not pinned by its memory meanwhile ...
        S["releasing"] = set(S["releasing"]) | {v_ for e_ in act if e_["status"] == "pending"
                                                for v_ in e_.get("p2_moves", ()) if v_ in S["nc_vars"]}
        S["releasing"] = set(S["releasing"]) - set(S["lead"])             # ... unless it is led (read where it should be)
        if S["offscreen"]:
            S["releasing"] = set(S["releasing"]) | S["offscreen"]           # out of view: kept, not read
        S["t0"] = t0
        S["stale"] = [r for r in S["stale"] if r["until"] > t0 + 3 - 12]      # out of the 12-latent window: forget
        place_ents(pipe)
        for en in S["ents"]:
            b_ = next((x for x in S["bind"] if x["var"] == en["var"]), None)
            reg = b_["region"] if (b_ is not None and en["var"] in S["nc_vars"]) else en["region"]
            nz = reg.view(30, 52).nonzero()
            bc = next((x for x in S["bind_cur"] if x["store"] is b_), None) if b_ is not None else None
            box = [int(nz[:, 1].min()), int(nz[:, 0].min()), int(nz[:, 1].max()) + 1, int(nz[:, 0].max()) + 1] if len(nz) else None
            st.setdefault("layer_log", []).append(dict(t0=t0, var=en["var"], area=int(reg.sum()), box=box, text=bc is not None,
                                                       free=bool(bc and bc.get("free")), shift=list(en.get("shift", (0, 0, 0)))))
        S.update(sub_idx=(sub_idx or None), acc=None, n=0)
        x = noise[:, t0:t0 + 3]
        steps = pipe.denoising_step_list
        for i, t in enumerate(steps):
            S["rho"], S["on"] = rho, True
            ts = torch.ones([b, 3], device=noise.device, dtype=torch.int64) * t
            _, pred = pipe.generator(noisy_image_or_video=x, conditional_dict=cond, timestep=ts, kv_cache=pipe.kv_cache1,
                                     crossattn_cache=pipe.crossattn_cache, current_start=t0 * fs)
            r = take_rho()
            if r is not None and not glob:
                rho = r
            if i < len(steps) - 1:
                nt = steps[i + 1]
                x = pipe.scheduler.add_noise(pred.flatten(0, 1), torch.randn_like(pred.flatten(0, 1)),
                                             nt * torch.ones([b * 3], device=noise.device, dtype=torch.long)).unflatten(0, pred.shape[:2])
        out[:, t0:t0 + 3] = pred
        S["rho"], S["on"] = rho, True                   # the clean context pass (writes the window)
        pipe.generator(noisy_image_or_video=pred, conditional_dict=cond, timestep=torch.ones_like(ts) * pipe.args.context_noise,
                       kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache, current_start=t0 * fs)
        take_rho()
        S["on"] = False
        for en in S["bind_cur"]:
            if en.get("acc") is not None and en["n"] > 0:
                r = (en["acc"] / en["n"]).view(-1, 30, 52).mean(0)
                r = (r - r.mean()).clamp(min=0)
                r = r / (r.max() + 1e-8)
                near = F.max_pool2d(en["region"].view(1, 1, 30, 52).float(), 7, stride=1, padding=3)[0, 0] > 0
                if en.get("free"):
                    near = torch.ones_like(near)
                new = (r > a.region_thr) & near             # the bound thing's region follows its words' map
                if new.any():
                    new = F.max_pool2d(new[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0
                    en["region"] = new.flatten()
                    en["store"]["region"] = en["region"]
            en["acc"], en["n"] = None, 0
        if rho is not None and len(act) == 1:     # accumulated scope of the active command (for a region commit)
            m = rho.view(3, 30, 52).mean(0)
            act[0]["scope"] = m if act[0]["scope"] is None else torch.maximum(act[0]["scope"], m)
        # ---- agent verification + commit
        t_end = t0 + 3
        def advance_steps(e, t_end):
            """one look per block at the running step; True once every step is over"""
            stp = e["steps"]
            while e["step_i"] < len(stp):
                cur = stp[e["step_i"]]
                el = t_end - e["step_on"]
                dur = max(3, int(round(cur["duration"] * 4 / 3)) * 3)
                last_ = e["step_i"] == len(stp) - 1 and bool(cur["sentence"].strip())
                guard = [dict(q=cur["guard"]["question"], a=cur["guard"]["answer"])]
                adv, why = False, ""
                if cur["sentence"].strip():
                    # a drawn step's sentence is shown for its planned time; from then on the agent looks at every block and
                    # the step is over the first time its result is seen (no re-wording). The command's own result (last
                    # step) is waited for up to 8.25 s, then judged (second look below, else unverified); a cause step not
                    # seen in twice its planned time hands on to its effect. A passing motion runs for its planned time.
                    if not e["lasting"]:
                        adv, why = el >= dur, "time"
                    elif el >= dur:
                        pg = p_checks(frame(pipe, out, t_end - 1), guard)
                        e["step_log"].append([t_end, e["step_i"], round(pg, 3)])
                        e["ghits"] = e.get("ghits", 0) + 1 if pg >= THR else 0
                        if e["ghits"] >= (K if last_ and not e.get("arrives") else 1):
                            adv, why = True, "guard"
                        elif last_ and el >= 33:
                            adv, why = True, "cap"
                        elif not last_ and el >= max(2 * dur, 12):
                            adv, why = True, "timeout"
                elif el >= 3:
                    # a waiting step (a condition brought by something else): checked from the start, needs K hits in a
                    # row, no timeout
                    pg = p_checks(frame(pipe, out, t_end - 1), guard)
                    e["step_log"].append([t_end, e["step_i"], round(pg, 3)])
                    e["ghits"] = e.get("ghits", 0) + 1 if pg >= THR else 0
                    if e["ghits"] >= K:
                        adv, why = True, "guard"
                if not adv:
                    break
                e["step_log"].append([t_end, e["step_i"], why])
                e["step_i"] += 1
                e["step_on"], e["ghits"] = t_end, 0
                if e["step_i"] < len(stp) and stp[e["step_i"]]["sentence"].strip():
                    e["p2_sentence"] = stp[e["step_i"]]["sentence"]     # routing follows the sentence of the running step
                break                               # the next step's sentence is shown from the next block on
            return e["step_i"] >= len(stp)

        for e in ev:                                    # passing actions with steps: they advance too, but never commit
            if e.get("steps") and not e["lasting"] and e["status"] == "pending" and t_end > e["on"]:
                if advance_steps(e, t_end):
                    e["status"], e["off"] = "done", min(e["off"], t_end)
        for e in ev:
            if not e["lasting"] or e["status"] not in ("pending", "unverified") or t_end <= e["on"]:
                continue
            if e.get("steps") and e["status"] == "pending" and "evid" not in e:
                evidence_select(pipe, out, e)
            ok = False
            if e["status"] == "unverified":
                # a command not seen by its cap keeps its text; the agent looks once per block and writes the memory when
                # the result is seen K times in a row (late commit); the step's own check must agree on the frame
                img_ = frame(pipe, out, t_end - 1)
                p_ = p_checks(img_, e["checks"]) if e["checks"] else 0.0
                g_ = (e.get("steps") or [{}])[-1].get("guard")
                if g_ and p_ >= THR:
                    p_ = min(p_, p_checks(img_, [dict(q=g_["question"], a=g_["answer"])]))
                e.setdefault("late_trace", []).append([t_end, round(p_, 3)])
                e["late_hits"] = e.get("late_hits", 0) + 1 if p_ >= THR else 0
                ok = e["late_hits"] >= K
                if ok:
                    e["late_commit"] = t_end
            elif e.get("steps"):
                ok = advance_steps(e, t_end)
                e["trace"].append([t_end, 1.0 if ok else 0.0])
            else:                                       # no step plan: hand over after the effect plan's duration
                ok = t_end - e["on"] >= (e["delay"] if e.get("delay") else a.commit_delay)
                if e.get("leave_min") is not None and not ok and t_end - e["on"] >= e["leave_min"]:
                    # the agent looks: hand over (drop its text and memory) once it is out of view
                    qs_ = ([dict(q=e["p2_done"]["question"], a=e["p2_done"]["answer"])] if e.get("p2_done") else
                           [dict(q=f"Is there a {d} anywhere in the image?", a="no") for d in e["leave_desc"]])
                    p_gone = p_checks(frame(pipe, out, t_end - 1), qs_)
                    e.setdefault("gone_trace", []).append([t_end, round(p_gone, 3)])
                    ok = p_gone >= THR
                e["trace"].append([t_end, 1.0 if ok else 0.0])
            if ok and e.get("steps") and e["status"] != "unverified":
                # the steps are over: was the command's result actually seen? Hand-over at the planned time gets one look
                # first; a result not seen gets a second opinion before it is reported unverified
                why_ = next((x[2] for x in reversed(e.get("step_log") or []) if isinstance(x[2], str) and x[2] != "retry"), "")
                seen_ = why_ == "guard"
                if why_ == "time" and e["checks"]:
                    p_ = p_checks(frame(pipe, out, t_end - 1), e["checks"])
                    e["handover_check"] = round(p_, 3)
                    seen_ = p_ >= THR
                if not seen_:
                    # second look (only here, so the cost is a few calls per such command): the program's checks on the last
                    # three blocks, K in a row, each where the step's own check agrees on the frame
                    hits_ = 0
                    g_ = (e.get("steps") or [{}])[-1].get("guard")

                    def ok_(img__):
                        if p_checks(img__, e["checks"]) < THR:
                            return False
                        return not (g_ and p_checks(img__, [dict(q=g_["question"], a=g_["answer"])]) < THR)
                    for back_ in (1, 4, 7):
                        if e["checks"] and t_end - back_ >= 0 and ok_(frame(pipe, out, t_end - back_)):
                            hits_ += 1
                            if hits_ >= K:
                                seen_, e["second_look"] = True, f"checks@-1..-{back_}"
                                break
                        else:
                            hits_ = 0
                if not seen_:
                    # not seen: reported as unverified, but the command is not taken back - the text keeps what it asked
                    # for, no memory is written, the agent keeps looking (late commit above); no retry, no re-wording
                    ok = False
                    e["status"], e["off"], e["not_done"] = "unverified", min(e["off"], t_end), dict(t=t_end, why=why_, kept_text=True)
            if ok:
                if e["cls"] != "global" and not any(o[0] == "create" for o in e["ops"]) and not (
                        {o[1] for o in e["ops"] if o[0] in ("set", "move", "del", "act")} & S["nc_vars"]):
                    commit_region(pipe, e, a)               # an opening object: its part of the base layer, new version
                    e["layer"] = "base-region"
                else:
                    layered_commit(pipe, e, a, t_end, rho, fs)
                gone = {o[1] for o in e["ops"] if o[0] == "del"}
                for v_ in e.get("_promoted", []):        # the sink now holds what the frame shows there: drop the temporary entity
                    pe = next((x for x in S["ents"] if x["var"] == v_ and x.get("promoted")), None)
                    if pe is not None:
                        S["ents"] = [x for x in S["ents"] if x is not pe]
                        if S["old_mask"] is not None:
                            S["old_mask"] = S["old_mask"] & ~pe["region"]
                S["bind"] = [en for en in S["bind"] if en["var"] not in gone]
                e["status"], e["commit"] = "done", t_end
                e["off"] = min(e["off"], t_end)     # the command text ends with its commit
                for v_, (sen, _) in st["nc"].items():
                    b_ = next((x for x in S["bind"] if x["var"] == v_), None)
                    if b_ is not None:
                        b_["sentence"] = sen
        if dup is not None and dup["t0"] == t0:
            # the program holds ONE of it: a block that shows more than one is drawn again, unless the copy was already there
            # before this block
            p_d, e_d = 0.0, None
            for k_d in dup["ks"]:
                e_c = next((x for x in ev if x["k"] == k_d), None)
                v_d = next((o[1] for o in (e_c or {}).get("ops", []) if o[0] == "create"), None)
                noun_ = re.sub(r"\d+$", "", v_d or "").replace("_", " ").strip()
                if e_c is None or not noun_ or (noun_.endswith("s") and not noun_.endswith("ss")):
                    continue                            # (a plural thing is not counted)
                p_c = p_checks(frame(pipe, out, t_end - 1), [dict(q=f"Is there more than one {noun_} in the image?", a="yes")])
                prev_ = S.setdefault("dup_prev", {}).get(k_d, 0.0)
                S["dup_seen_now"] = dict(S.get("dup_seen_now") or {}, **{str(k_d): p_c})
                if prev_ >= THR:
                    continue
                if p_c > p_d:
                    p_d, e_d = p_c, e_c
                    dup["k"] = k_d
                if p_d >= THR:
                    break
            accept_ = {int(k_): v_ for k_, v_ in (S.get("dup_seen_now") or {}).items()}
            if e_d is not None:
                tries_ = dup.setdefault("tries", 0)
                if p_d >= THR and tries_ < K:
                    cur, cond, rho, rho_cmd = snapshot.restore(pipe, out, ev, st, texts, dup["state"])
                    noise[:, t0:t0 + 3] = torch.randn_like(noise[:, t0:t0 + 3])
                    next(x for x in ev if x["k"] == dup["k"]).setdefault("resample", []).append([t0, round(p_d, 3)])
                    dup["tries"] = tries_ + 1
                    T0[0] = t0 - 3
                    continue
                elif p_d >= THR:
                    next(x for x in ev if x["k"] == dup["k"]).setdefault("resample", []).append([t0, round(p_d, 3), "kept"])
            S.setdefault("dup_prev", {}).update(accept_)
            S["dup_seen_now"] = {}
    return view_video(out), ev, st, texts