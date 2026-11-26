"""The program's text view: token lookup in the prompt, the agent's rewrites of the scene description, and the checks that
keep every sentence the generator reads in agreement with the program."""
import re

from . import vlm

TEXTLOG = [None]    # the check of the last rewrite (logged with it)

TEXT_STATES = ('Scene description: "{d}"\nWorld-state change (program notation): "{l}"\nDoes the scene description clearly state '
               'this state, without also saying the opposite? Answer with exactly one word: yes or no.')
TEXT_MENTION = 'Scene description: "{d}"\nDoes the scene description mention {x}? Answer with exactly one word: yes or no.'
PROMPT_CONTRA = ('Facts about the current state of a scene (program notation):\n{f}\nText given to a video generator: "{t}"\n'
                 'Does the text say anything that contradicts one of these facts? Answer with exactly one word: yes or no.')
PROMPT_FIX = ('Facts about the current state of a scene (program notation):\n{f}\nText given to a video generator: "{t}"\nThe text '
              'contradicts some of these facts. Rewrite it so that it agrees with every fact: change only the words that contradict '
              'a fact and keep everything else, including what moves and what happens. If something is no longer in the scene, '
              'simply leave it out: never write that something is absent or gone. Output only the text.')
PROMPT_FIX_GONE = ('Facts about the current state of a scene (program notation):\n{f}\nText given to a video generator: "{t}"\nThe '
                   'text contradicts some of these facts. Rewrite it so that it agrees with every fact: change only the words that '
                   'contradict a fact and keep everything else, including what moves and what happens. A video generator draws '
                   'whatever the text names, so a thing that is no longer in the scene must not be named at all, not even as absent '
                   'or gone. If nothing is left of the text, output NONE. Output only the text.')
GONE = " is no longer in the scene"


def tok_ids(tok, text):
    ids, mask = tok([text], return_mask=True, add_special_tokens=False)
    return [i for i in ids[0, : int(mask[0].sum())].tolist() if i != 0]


def find(seq, sub, start=0):
    for s in range(start, len(seq) - len(sub) + 1):
        if seq[s:s + len(sub)] == sub:
            return s
    return -1


def groups(tok, scene, cmd, subject):
    """token indices (in the prompt  scene + " " + cmd) of the scene part and of the subject words inside the command"""
    full = tok_ids(tok, " ".join(x for x in (scene, cmd) if x))
    sc = tok_ids(tok, scene) if scene else []
    n_sc = len(sc) if full[:len(sc)] == sc else max(0, find(full, tok_ids(tok, cmd)[:3]))
    scene_idx = list(range(n_sc))
    sub_idx = []
    if cmd and subject:
        for w in [subject] + subject.split()[::-1]:
            ws = tok_ids(tok, w)
            s = find(full, ws, n_sc)
            if ws and s >= 0:
                sub_idx = list(range(s, s + len(ws)))
                break
    return scene_idx, sub_idx


def rewrite_scene(scene, cmd, code_lines, new_obj=None):
    """the scene description after a lasting change, as a still state; it must state every line of the change"""
    add = (f"The {new_obj} is now part of the scene: add it to the description, saying where it is, as a still state. Do not "
           "add any other new object, animal or person." if new_obj else
           "Do not add any new object, animal or person that is not already in the description.")
    prompt = (f"A video shows this scene: \"{scene}\"\nThis has just happened and is now permanent: \"{cmd}\" "
              f"(world-state change: {'; '.join(code_lines)}).\nRewrite the scene description so that it describes the scene as "
              "it is NOW, as a still state: say what is there and how it looks, never what happened or moved (no verbs like "
              "flies, blows, falls, turns). Do not copy the event sentence. Change only what this requires; keep every other "
              "word, the order and the style. If something is gone, simply leave it out: never write that something is "
              "absent or missing (no 'no X', 'without X', 'there is no X'). " + add + " Output only the new description.")
    t = vlm.line(prompt) or scene
    return text_view_check(prompt, code_lines, t)


def text_holds(d, line):
    w = line.split()
    if w[0] == "del":                                   # a thing that is gone is simply left out of the description
        return 1 - vlm.p_text(TEXT_MENTION.format(d=d, x="the " + re.sub(r"\d+$", "", w[1]).replace("_", " ")))
    return vlm.p_text(TEXT_STATES.format(d=d, l=line))


def text_view_check(prompt, lines, t):
    """if the rewritten description does not state a line of the change, one more rewrite, told which lines are missing; the
    version that states more of them is kept"""
    fails = [l for l in lines if text_holds(t, l) < vlm.THR]
    TEXTLOG[0] = dict(first=t, fails=fails)
    if fails:
        t2 = vlm.line(prompt + f' A first attempt was: "{t}". It does not clearly state: {"; ".join(fails)}. Write the description '
                      "again so that it states each of these, and change any words that say otherwise.")
        if t2:
            fails2 = [l for l in lines if text_holds(t2, l) < vlm.THR]
            TEXTLOG[0].update(second=t2, fails2=fails2)
            if len(fails2) < len(fails):
                t = t2
    return t


def state_facts(st, running=(), touched=(), after=-1):
    """the program's current values (properties, world variables, removed things), as written into the text view so far.
    A change still running is not a fact yet; nor is anything a running command acts on; a sentence planned for command
    `after` already took the state before it into account."""
    cur = {}
    for r in st["rewrites"]:
        if "lines" not in r or r.get("event") in running or r.get("event", 1 << 30) <= after:
            continue
        for l in r["lines"]:
            w = l.split()
            if w and w[0] in ("set", "world"):
                cur[l.split("=")[0].strip() if w[0] == "set" else " ".join(w[:2])] = l
            elif len(w) >= 2 and w[0] == "del":
                for k_ in [k_ for k_ in cur if k_.startswith(f"set {w[1]} ")]:
                    cur.pop(k_)
                cur["del " + w[1]] = re.sub(r"[0-9]+$", "", w[1]).replace("_", " ") + GONE
            elif len(w) >= 2 and w[0] == "create":
                cur.pop("del " + w[1], None)
    if touched:
        cur = {k_: v_ for k_, v_ in cur.items() if k_.split()[1] not in touched}
    return list(cur.values())


def prompt_agree(cmd, facts, st):
    """a sentence shown to the generator (planned before the run) must not contradict the program's current state; if it does,
    the agent changes only the contradicting words (kept if the new version agrees). A sentence naming a removed thing is
    rewritten without it, or dropped if it was only about it."""
    if not facts:
        return cmd
    key = (cmd, tuple(facts))
    memo = st.setdefault("prompt_fix", {})
    if key in memo:
        return memo[key]
    f_ = "\n".join(facts)
    out = cmd
    if vlm.p_text(PROMPT_CONTRA.format(f=f_, t=cmd)) >= vlm.THR:
        gone_ = [x[:-len(GONE)] for x in facts if x.endswith(GONE)]
        names_gone = any(vlm.p_text(TEXT_MENTION.format(d=cmd, x=f"a {g_}")) >= vlm.THR for g_ in gone_)
        new = vlm.line((PROMPT_FIX_GONE if names_gone else PROMPT_FIX).format(f=f_, t=cmd), max_tokens=300)
        if names_gone and new.strip(" .").upper() == "NONE":
            new = " "
        if new and (not new.strip() or vlm.p_text(PROMPT_CONTRA.format(f=f_, t=new)) < vlm.THR):
            new = new.strip()
            out = new
            st.setdefault("prompt_fix_log", []).append(dict(old=cmd, new=new, facts=facts))
    memo[key] = out
    return out


def state_sentence(obj, cmd):
    """one short still-state sentence about a newcomer after a verified command (used when the plan has none)"""
    prompt = (f"This has just happened in a video: \"{cmd}\". Write one short sentence (at most 15 words) that describes the "
              f"{obj} as it is now, as a still state: what it looks like and where it is. No verbs of motion. Output only the sentence.")
    try:
        return vlm.chat(prompt, 40).strip().strip('"').split("\n")[0].strip()
    except Exception:
        return ""
