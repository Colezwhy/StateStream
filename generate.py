"""Generate interactive videos with StateStream on a frozen LongLive-1.3B.

  CUDA_VISIBLE_DEVICES=0 python generate.py --out outputs/examples --ids attic_trunk_owl --seeds 1

Every video is written as <out>/<script id>_s<seed>.mp4 (16 fps, 832x480) next to a .json log (the agent's checks and
commits, the prompt every 3 s, the scene rewrites). Videos that already exist are skipped, so several processes can share
one output folder."""
import argparse
import json
import os
import time
from types import SimpleNamespace

import torch

from statestream import rollout as RO
from statestream.memory import install
from statestream.pipeline import build

HERE = os.path.dirname(os.path.abspath(__file__))
D = f"{HERE}/examples"
LOG_KEYS = ("k", "on", "cmd", "cls", "subject", "status", "trace", "commit", "region_frac", "owner_cut", "layer", "gone_trace",
            "steps", "step_log", "not_done", "second_look", "handover_check", "leaves", "arrives", "absence", "evid", "checks",
            "resample", "late_trace", "late_commit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--scripts", default=f"{D}/scripts.json", help="interaction scripts: scene + timed commands")
    ap.add_argument("--program", default=f"{D}/programs_compiled.json", help="the agent's compiled world programs")
    ap.add_argument("--plan_effects", default=f"{D}/plans_effects.json", help="the agent's effect plans")
    ap.add_argument("--plan_steps", default=f"{D}/plans_steps.json", help="the agent's step plans")
    ap.add_argument("--config", default=f"{HERE}/configs/statestream.json", help="hyper-parameters")
    ap.add_argument("--ids", nargs="+", default=None, help="script ids (default: all)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seconds", type=float, default=36.0)
    args = ap.parse_args()
    a = SimpleNamespace(**json.load(open(args.config)))
    from einops import rearrange
    from torchvision.io import write_video
    scripts = {x["id"]: x for x in json.load(open(args.scripts))}
    RO.PLANS2.update(json.load(open(args.plan_effects)))
    RO.PLANS4.update(json.load(open(args.plan_steps)))
    AG = {}
    for c in json.load(open(args.program)):
        if c["k"] >= 0:
            AG.setdefault(c["id"], {})[c["k"]] = c
        else:
            RO.OPENING[c["id"]] = c
    pipe = build()
    torch.set_grad_enabled(False)
    install(pipe)
    n_lat = int(args.seconds * 4) // 3 * 3
    for sid in args.ids or list(scripts):
        for seed in args.seeds:
            path = f"{args.out}/{sid}_s{seed}.mp4"
            if os.path.exists(path) or os.path.exists(path + ".lock"):
                continue
            os.makedirs(args.out, exist_ok=True)
            open(path + ".lock", "w").close()
            t0 = time.time()
            video, ev, st, texts = RO.rollout(pipe, a, scripts[sid], AG, seed, n_lat)
            v = rearrange(video, "b t c h w -> b t h w c").float().cpu()
            write_video(path, (255.0 * v[0]).to(torch.uint8), fps=16)
            log = [{k: e[k] for k in LOG_KEYS if k in e} for e in ev]
            json.dump(dict(id=sid, seed=seed, tag=os.path.basename(os.path.normpath(args.out)), config=vars(a),
                           script=scripts[sid], texts=texts[::4], layer_log=st.get("layer_log", []),
                           plan_log=st.get("plan_log", []), events=log, scene_rewrites=st["rewrites"],
                           prompt_fix_log=st.get("prompt_fix_log", []), seconds=round(time.time() - t0, 1)),
                      open(path.replace(".mp4", ".json"), "w"), indent=1)
            os.remove(path + ".lock")
            print(f"{sid} s{seed} {[(e['k'], e['status'], e.get('region_frac')) for e in ev if e['lasting']]} "
                  f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
