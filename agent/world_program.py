"""World-state agent: the VLM (Qwen3-VL-8B, text only) keeps the world of each interaction script as a small Python
program. It first writes the program for the opening scene, then, one command at a time and without seeing later commands,
appends only the lines the command changes (a command that branches on the current state is first resolved against the
program). The compiler turns every appended diff into what the generator uses: the memory operation class, the lasting ops,
the subject words (the noun phrase's head) and the yes/no checks.

  python -m agent.world_program gen <scripts.json> <programs.json>        # writes <programs>.json and <programs>_compiled.json
  python -m agent.world_program compile <scripts.json> <programs.json>    # compile only"""
import ast
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from agent.llm import chat as _chat

_PREP = r"\b(?:with|in|on|wearing|holding|carrying|near|at|under|beside|by|from|of|inside|behind|next|and)\b"
_QUANT = {"bunch", "group", "flock", "pair", "pile", "stack", "cluster", "row", "herd", "school", "swarm", "line", "set", "piece",
          "plate", "bowl", "cup", "glass", "jar", "basket", "bag", "box", "scoop", "jug", "dish", "slice", "layer", "sheet", "heap"}


def np_core(desc):
    """(words, head index) of a description's core noun phrase: articles dropped; cut at the first comma, preposition or
    participle (-ing / -ed after the first word); 'a bunch of balloons' -> the noun after 'of'"""
    d = re.sub(r"[^a-z\u00e0-\u00ff' ,-]", " ", desc.lower())
    d = re.sub(r"\b(?:a|an|the)\b", " ", d)
    first = d.split(",")[0]
    parts = re.split(r"(" + _PREP + r")", first)
    seg = parts[0].split()
    if seg and seg[-1] in _QUANT and len(parts) >= 3 and parts[1].strip() == "of":
        nxt = re.split(_PREP, parts[2])[0].split()
        if nxt:
            seg = nxt
    cut = next((i for i, w in enumerate(seg) if i >= 1 and w.endswith("ing")), None)     # "man walking", "lantern glowing ..."
    if cut is not None:
        seg = seg[:cut]
    while len(seg) > 1 and seg[-1].endswith("ed"):
        seg = seg[:-1]
    return seg, len(seg) - 1


RULES = """You are the world-state agent of an interactive video generator. You keep the state of the world shown in the
video as a small Python program. The program says only what exists and what state it is in - no geometry, no pixels.
Statements you may use:
  name = Thing("short visual description", at="where it is")      # an object, plant, vehicle, part of a building ... in view
  name = Creature("short visual description", at="where it is")   # a person or an animal in view
  name = Part("short visual description", of=other_name)          # names a part that was already there (a car's hood)
  name.<property> = "value"      # a lasting change of that thing (e.g. door.state = "wide open", lamp.light = "on")
  del name                       # the thing leaves the view or is destroyed for good
  world.<property> = "value"     # a scene-wide condition: sky, light, time_of_day, weather, fog, season
  name.act("what it does", seconds=N)   # a short motion that leaves no lasting change
  verify("yes/no question about one frame", "yes" or "no")   # how a viewer checks one lasting result on screen
Rules:
- every thing gets its own descriptive snake_case name (never x, obj, thing); never reuse a name for a different thing;
- every part the scene mentions separately is its own Thing (the door of a house, a straw in a drink, logs of a fire),
  so that it can change on its own later; never delete a thing because one of its parts changed;
- property names are real words (state, light, position, color, condition ...), never "attr";
- weather and light that fill the scene (fog, rain, snow, storm clouds, sunset, night) are always world.<property>,
  even when the command says what they cover;
- after the lasting lines of a command, one verify(...) per lasting result: a short yes/no question that a viewer can
  answer from a single frame, and the answer that is true once the result is there; no verify for a pure motion;
- write every lasting result the command causes, also the ones it does not spell out, as lines of the things involved
  (a full glass knocked off a table: the liquid is spilled on the floor; a glass vase dropped on stone breaks; snow left in
  hot sun melts into a puddle); a thing that ends up out of view is a del, never .at = "out of view"; nothing the
  command does not cause;
- "it", "the thing that ...", "what was put / left / taken ..." name a thing already in the program: use that name
  (e.g. crow.at = "on the red watering can");
- a command can depend on the world as it is now ("if it is raining, ...; otherwise ...", "the thing that fell", "what the
  wind blew off", "the bird that flew away"): look it up in the program so far, write only the lines of what actually
  happens, about the concrete thing the words refer to; a condition is only checked, never made true by your lines;
- no other statements, no imports, comments at most 8 words.

Example. Scene: "A kettle sits on a gas stove in a small kitchen; a grey cat sleeps on the windowsill; it is morning."
```python
stove = Thing("gas stove", at="kitchen counter")
kettle = Thing("steel kettle", at="on the stove")
windowsill = Thing("white windowsill", at="back wall")
cat = Creature("grey cat, asleep", at="on the windowsill")
world.time_of_day = "morning"
```
Command at 4 s: "The cat wakes up, stretches and jumps down out of view." -> new lines:
```python
cat.act("wakes up, stretches and jumps down", seconds=3)
del cat
verify("Is there a grey cat on the windowsill?", "no")
```
Command at 10 s: "The kettle starts to whistle and steam pours from its spout." -> new lines:
```python
kettle.act("whistles", seconds=3)
kettle.steam = "steam pouring from the spout"
verify("Is steam pouring from the kettle's spout?", "yes")
```
Command at 13 s: "The stove's flame goes out." -> new lines:
```python
stove_flame = Part("blue gas flame", of=stove)
stove_flame.act("flickers and goes out", seconds=2)
stove_flame.state = "out"
verify("Is there a blue gas flame under the kettle?", "no")
```
Command at 16 s: "Steam curls gently above the stove." -> new lines:
```python
kettle.act("steam curls gently", seconds=3)
```"""
INIT = RULES + """

Write the program for the opening scene of this video:
{scene}
Output only Python code."""
STEP = RULES + """

Current program:
```python
{code}
```
At {t} s the user types this command: "{cmd}"
Write ONLY the new lines to append so that the program describes the world while the command happens and after it:
- use the existing names; if the command changes a part that has no name yet (a car's hood, a ship's lights, a
  train's doors), first name it with Part(...); then one name.act(...) for the motion itself (shown only while it runs);
- then a Thing / Creature / property assignment / del for each lasting result (what is still true after it ends);
  a newcomer is a new Thing or Creature; something that leaves or is destroyed is a del (a thing that goes out of
  view is deleted, not moved to a place out of view with .at);
- if the command is only a motion that ends by itself (sways, trembles, flickers, drifts), write only the act line;
- never repeat unchanged lines.
Output only Python code."""


def chat(prompt):
    txt = _chat(prompt, 700, timeout=300)
    m = re.search(r"```(?:python)?\n(.*?)```", txt, re.S)
    return (m.group(1) if m else txt).strip("\n")


class _Obj:
    def __init__(self, desc="", at=None, of=None):
        self.desc = desc

    def act(self, what="", seconds=None):
        pass


def _words(x):
    return {w[:-1] if w.endswith("s") else w for w in re.findall(r"[a-z]+", x.lower()) if len(w) > 2}


def check(prefix, code, cmd=None):
    """None if the program runs and every lasting line of the diff touches something the command mentions, else the
    error message for the agent (runtime check of the world program)"""
    try:
        ast.parse(prefix + "\n" + code)
    except SyntaxError as e:
        return f"not valid Python: {e.msg}, line {e.lineno}"
    env = {"Thing": _Obj, "Creature": _Obj, "Part": _Obj, "world": _Obj(), "verify": lambda q="", a="yes": None}
    try:
        exec(prefix, env)
    except Exception:
        pass                                            # earlier diffs were accepted already
    desc = {k: v.desc for k, v in env.items() if isinstance(v, _Obj) and k != "world"}
    try:
        exec(code, env)
    except Exception as e:
        return f"running it raises {type(e).__name__}: {e}"
    if cmd is None:
        return None
    cw = _words(cmd)
    for node in ast.parse(code).body:
        tgt = None
        if isinstance(node, ast.Delete) and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute) and isinstance(node.targets[0].value, ast.Name):
            tgt = node.targets[0].value.id
        if tgt and tgt != "world" and tgt in desc:
            if not (_words(tgt.replace("_", " ") + " " + desc[tgt]) & cw):
                return (f"the line `{ast.unparse(node)}` changes {tgt}, which the command does not mention; a command only "
                        f"changes what it talks about")
    return None


def ask_code(prompt, prefix="", cmd=None):
    """the agent's code, run and checked; up to two repairs with the error message"""
    log, code, err = [], None, None
    for k in range(3):
        code = chat(prompt if k == 0 else prompt + f"\n\nYour previous answer:\n```python\n{code}\n```\nis wrong: {err}. "
                                                   f"Write the new lines again. Output only Python code.")
        err = check(prefix, code, cmd)
        if err is None:
            return code, log
        log.append(dict(code=code, err=err))
    return code, log


BRANCH = """A user gives a command to a video generator: "{cmd}"
Does the command choose what happens from how the world is now, with a different outcome when it is not so ("if ..., ...;
otherwise ..." / "if ..., ...; if not, ...")? If not, answer {{"branch": null}}. If yes, copy the words of the command:
{{"branch": {{"question": "<the condition as a yes/no question>", "then": "<what happens if yes>", "else": "<what happens if no>"}}}}
Answer with JSON only."""
HOLDS = """The world shown in a video, as a program (later lines are later changes):
```python
{code}
```
Answer from this program only: {q} Answer with JSON only: {{"answer": "yes" or "no"}}"""


def _norm(x):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", x.lower()).split())


def resolve(cmd, code):
    """a command that branches on the current state becomes the branch that applies (the agent looks the condition up in the
    program); returns (command to compile, branch record or None)"""
    try:
        b = json.loads(re.search(r"\{.*\}", chat(BRANCH.format(cmd=cmd)), re.S).group(0)).get("branch")
    except Exception:
        return cmd, None
    if not b or not all(isinstance(b.get(k), str) and b[k].strip() for k in ("question", "then", "else")):
        return cmd, None
    if _norm(b["then"]) not in _norm(cmd) or _norm(b["else"]) not in _norm(cmd):
        return cmd, None                                # not the command's own words
    try:
        ans = json.loads(re.search(r"\{.*\}", chat(HOLDS.format(code=code, q=b["question"].strip())), re.S).group(0)).get("answer")
    except Exception:
        return cmd, None
    pick = b["then"] if ans == "yes" else b["else"]
    pick = pick.strip().rstrip(".") + "."
    return pick[0].upper() + pick[1:], dict(question=b["question"], answer=ans, then=b["then"], other=b["else"])


def run_script(s):
    code, log = ask_code(INIT.format(scene=s["scene"].strip()))
    steps = [dict(t=None, cmd=None, diff=code, repairs=log)]
    for e in s["events"]:
        cmd_, br = resolve(e["cmd"].strip(), code)
        d, log = ask_code(STEP.format(code=code, t=e["t"], cmd=cmd_), prefix=code, cmd=cmd_)
        steps.append(dict(t=e["t"], cmd=e["cmd"].strip(), cmd_resolved=cmd_, branch=br, diff=d, repairs=log))
        code = code + "\n\n# " + f"{e['t']} s: {e['cmd'].strip()}"[:90] + "\n" + d
    return dict(id=s["id"], scene=s["scene"].strip(), steps=steps, program=code)


# ---------------------------------------------------------------- compiler
def _str(n):
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None


def subject_of(desc_, cmdl, tgt):
    """the subject words: the noun phrase's own head and the words before it ("brown cow with a bell" -> "brown cow"), as
    they appear in the command (articles allowed); else the last word of the variable name that appears in the command"""
    words, head = np_core(desc_)
    for n in range(len(words), 0, -1):
        i = head - n + 1
        if i < 0:
            continue
        pat = r"\b" + r"\s+(?:(?:a|an|the)\s+)?".join(re.escape(w) for w in words[i:head + 1]) + r"s?\b"
        m_ = re.search(pat, cmdl)
        if m_:
            return m_.group(0)
    for w in reversed(tgt.split("_")):
        if len(w) > 2 and re.search(r"\b" + re.escape(w) + r"s?\b", cmdl):
            return w
    return None




def compile_all(res, S):
    out = []
    for r in res:
        s = S[r["id"]]
        objs = {}                                   # var -> dict(desc, born: "scene" | event index, kind)
        changed = set()                             # (var, attr) set by an earlier command
        for k, st in enumerate(r["steps"]):
            try:
                tree = ast.parse(st["diff"])
            except SyntaxError:
                tree = ast.Module(body=[], type_ignores=[])
            ops = []
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    tg = node.targets[0]
                    if isinstance(tg, ast.Name) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "Part":
                        desc = _str(node.value.args[0]) if node.value.args else tg.id
                        objs[tg.id] = dict(desc=desc or tg.id, born="scene", kind="Part")
                        ops.append(("name", tg.id, desc or tg.id))
                    elif isinstance(tg, ast.Name) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") in ("Thing", "Creature"):
                        desc = _str(node.value.args[0]) if node.value.args else tg.id
                        ops.append(("create", tg.id, desc or tg.id))
                        objs[tg.id] = dict(desc=desc or tg.id, born="scene" if k == 0 else k - 1, kind=node.value.func.id)
                    elif isinstance(tg, ast.Attribute) and isinstance(tg.value, ast.Name):
                        val = _str(node.value) or ast.unparse(node.value)
                        if tg.value.id == "world":
                            ops.append(("world", tg.attr, val))
                        else:
                            ops.append(("set", tg.value.id, f"{tg.attr} = {val}"))
                elif isinstance(node, ast.Delete):
                    for tg in node.targets:
                        if isinstance(tg, ast.Name):
                            ops.append(("del", tg.id, ""))
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) \
                        and node.value.func.id == "verify":
                    args_ = [_str(x) for x in node.value.args]
                    ops.append(("verify", args_[0] if args_ else "", (args_[1] if len(args_) > 1 else "yes") or "yes"))
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) \
                        and node.value.func.attr == "act":
                    who = node.value.func.value.id if isinstance(node.value.func.value, ast.Name) else "?"
                    ops.append(("act", who, _str(node.value.args[0]) if node.value.args else ""))
            if k == 0:
                out.append(dict(id=r["id"], k=-1, ops=ops))
                continue
            e = s["events"][k - 1]
            lasting = [o for o in ops if o[0] not in ("act", "name", "verify")]
            checks = [dict(q=o[1], a=o[2]) for o in ops if o[0] == "verify"]
            # memory-operation class from the diff syntax (priority: world > del > create > set)
            cls, tgt = "transient", None
            for want in ("world", "del", "create", "set"):
                hit = [o for o in lasting if o[0] == want]
                if hit:
                    tgt = hit[0][1]
                    if want == "del":
                        born = objs.get(tgt, {}).get("born", "scene")
                        cls = "remove" if born == "scene" else "override"
                    elif want == "set":
                        attr = hit[0][2].split(" = ")[0]
                        born = objs.get(tgt, {}).get("born", "scene")
                        cls = "override" if (tgt, attr) in changed or born != "scene" and any(
                            o2 for o2 in changed if o2[0] == tgt) else "change"
                    else:
                        cls = {"create": "create", "world": "global"}[want]
                    break
            for o in lasting:
                if o[0] == "set":
                    changed.add((o[1], o[2].split(" = ")[0]))
            subj = None
            if tgt and cls != "global":
                subj = subject_of((objs.get(tgt, {}).get("desc") or "").lower(), e["cmd"].lower(), tgt)
            for o in lasting:
                if o[0] == "del":
                    objs.pop(o[1], None)
            rec = dict(id=r["id"], k=k - 1, t=e["t"], cmd=e["cmd"], cmd_resolved=st.get("cmd_resolved") or e["cmd"], cls=cls,
                       target=tgt, subject=subj, ops=ops, world=[o for o in ops if o[0] == "world"], checks=checks)
            out.append(rec)
    return out


if __name__ == "__main__":
    mode, scr, prog = sys.argv[1:4]
    S = {s["id"]: s for s in json.load(open(scr))}
    if mode == "gen":
        with ThreadPoolExecutor(10) as ex:
            res = list(ex.map(run_script, list(S.values())))
        json.dump(res, open(prog, "w"), indent=1)
        print("wrote", len(res))
    comp = compile_all(json.load(open(prog)), S)
    json.dump(comp, open(prog.replace(".json", "_compiled.json"), "w"), indent=1)
    print("compiled", sum(c["k"] >= 0 for c in comp), "commands")
