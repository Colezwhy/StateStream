"""What the agent accepts as evidence that a command happened: questions that tell the state after the command from the state
before it, chosen once per command on the frame before it.

  arrival / departure of a program variable: the least specific existence question that discriminates - the variable's kind
      (its name, e.g. "cow") before its description ("brown cow with a bell"); a departure needs the thing to be seen before,
      an arrival needs it not to be seen before; if neither discriminates, the description is kept
  any other check: if it already holds before the command, the agent writes one new question with the frame in view and keeps
      it only if it does not hold there; the program's checks that already hold are dropped"""
import re

from .vlm import THR, frame, image_line, p_checks

GUARD_PRE = """Image: a video frame just before this command was given: "{cmd}".
The question "{q}" already has the answer "{a}" in this frame, so it cannot show whether the command has happened.
Write ONE short yes/no question about something visible that the command changes in this scene, whose answer is "{a}" only
after the command has happened. Answer with the question only."""


def exist_q(d_, anywhere):
    d_ = d_.strip()
    art_ = "" if d_.lower().startswith(("a ", "an ", "the ", "some ")) else ("an " if d_[:1].lower() in "aeiou" else "a ")
    return f"Is there {art_}{d_}{' anywhere' if anywhere else ''} in the image?"


def evidence_select(pipe, out, e):
    pre = frame(pipe, out, max(e["on"] - 1, 0))
    e["steps"] = [dict(x) for x in e["steps"]]          # (the plan dicts are shared: edit this command's copy only)
    g = e["steps"][-1]["guard"] = dict(e["steps"][-1]["guard"])
    log = []
    if e.get("evid_vars"):
        kind, items = e["evid_vars"]
        a_after, a_before = ("no", "yes") if kind == "del" else ("yes", "no")
        qs = []
        for v_, d_ in items:
            noun = re.sub(r"\d+$", "", v_).replace("_", " ").strip()
            chosen = None
            for cand in dict.fromkeys([noun, d_]):
                q_ = exist_q(cand, kind == "del")
                p_ = p_checks(pre, [dict(q=q_, a=a_before)])
                log.append([q_, round(p_, 3)])
                if p_ >= THR:
                    chosen = q_
                    break
            qs.append(dict(q=chosen or exist_q(d_, kind == "del"), a=a_after))
        e["checks"] = qs
        g["question"], g["answer"] = qs[0]["q"], a_after
    else:
        p_ = p_checks(pre, [dict(q=g["question"], a=g["answer"])])
        log.append([g["question"], round(p_, 3)])
        if p_ >= THR:
            nq = image_line(pre, GUARD_PRE.format(cmd=e["cmd"], q=g["question"], a=g["answer"]))
            if nq.endswith("?") and 8 < len(nq) < 200:
                p2_ = p_checks(pre, [dict(q=nq, a=g["answer"])])
                log.append([nq, round(p2_, 3)])
                if p2_ < THR:
                    g["question"] = nq
        if e.get("checks"):
            keep_ = [c for c in e["checks"] if p_checks(pre, [c]) < THR]
            e["checks"] = keep_ or [dict(q=g["question"], a=g["answer"])]
    e["evid"] = log
