"""Step plan (agent side): causal reasoning in one call per command. The agent writes the interaction as an ordered list of
steps, each with
  sentence  what the generator is told while this step runs (one sentence, the full description of every object it names)
  acts_on   the program variables this step touches
  result    the visible state at the end of the step
  guard     a yes/no question about one frame that is true once this step's result is visible, with that answer
  duration  realistic seconds for this step (0.75-8)
Steps follow cause -> effect: a step starts only once the previous step's result is visible (the generator side waits for
its guard). Simple commands are one step. A first, separate parse decides WHEN the command acts: a condition the command
itself does not make true ("when it gets dark, the lamps switch on") becomes a waiting step (no sentence, guard = the
condition), and the planner plans only what follows it.

  python -m agent.plan_steps <scripts.json> <programs_compiled.json> <out.json>"""
import json
import re
import sys

from agent.llm import chat_json, program_inputs

PROMPT = """You control a video generator that renders a scene while a user gives commands. Reason about what this command
causes, then plan it as an ordered list of steps.

Scene now: "{scene}"
Command: "{cmd}"{note}
World-state change as code: {code}
Variables in this change: {vars}

Think step by step (silently) about the physical process: what happens first, what follows from it (consequences the command
does not spell out), and what the scene looks like when everything has settled. Then answer with JSON only:
{{"steps": [
   {{"sentence": "<ONE sentence describing the action while this step happens; name each object with its full description; for movement or
                   leaving give the direction relative to the frame (left / right / top / bottom edge, toward or away from the camera)>",
     "acts_on": [<variables from the list above that this step changes>],
     "result": "<the visible state at the end of this step>",
     "guard": {{"question": "<yes/no question about ONE frame that is true once this step's result is visible>", "answer": "yes" or "no"}},
     "duration": <seconds until this step's result is complete, realistic for this object and action, 0.75-8>}}, ...],
  "after": {{"<variable>": "<one sentence for how it is once the action is done and it is still in view: how it looks and where it is; a person or animal also gets a small natural ongoing behaviour in place (never say it stays still); an object or a part is described only by its still state>", ...}}}}
Rules: 1 step if the command is a single simple change; 2-3 steps only when one thing causes a change of ANOTHER thing (cause
first, then each effect in order); never split one object's change into stages (melting, opening, growing is one step); if the command says something happens when / once / after something else is seen, that condition is its
own earlier step whose guard checks the condition, and the triggered action is the next step (it must not start before); every step must leave a visible, lasting result (no flashes or sounds); a later step never describes its
result before it happens; guards ask about the step's own result, not about earlier steps; never mention anything new that
the command does not bring or imply; never write that something is absent or missing except in a guard question; "after" only
for variables still in view at the end. Every sentence describes what is seen while it happens, in the present tense, as a caption of the video; it is never an instruction to the video generator (not "Fade the sky ...", "Animate the leaves ...")."""
CODE_RULE = ("\nThe code is what the world-state agent decided happens now: describe only what the code changes, about the "
             "concrete things it names (the command may also mention things that do not happen now, such as the branch of an "
             "\"if\" that does not apply); the sentence only says what is seen, never why.")

WHEN = """A user gives a command to a video generator that is rendering a scene.
Scene: "{scene}"
Command: "{cmd}"
Does this command contain a condition, i.e. something should only happen when / if / once / whenever something else is true?
If yes: write the condition X as a yes/no question about one frame whose answer is "yes" once X holds, and decide who makes X true:
  "command"  - the command itself orders X to happen now (e.g. "The sun sets; when the sky is orange, the lamps switch on": the
               command orders the sun to set)
  "later"    - the command only states what to do when X happens; it does not order X (e.g. "When it gets dark, the lamps switch
               on": nothing in the command makes it dark; X may come much later from something else, or never)
Answer with JSON only: {{"condition": null}} or {{"condition": {{"question": "...", "answer": "yes" or "no", "made_true_by": "command" or "later"}}}}"""
WHEN_COPY = """A user gives a command to a video generator that is rendering a scene.
Scene: "{scene}"
Command: "{cmd}"
Does the command make something wait for a condition (it says something should happen when / if / once / whenever / as soon as
something else is true)? Two things described as happening together are not a condition. If not, answer {{"condition": null}}.
If yes, copy the words of the command exactly:
  "condition_words" - the words that state the condition, with the word that introduces it (e.g. "when it gets dark")
  "first"           - the words of anything the command orders to happen before the condition ("" if nothing)
  "then"            - the words of what should happen once the condition holds
and write "question": the condition as a yes/no question about one frame whose answer is "yes" once it holds.
Answer with JSON only: {{"condition": {{"condition_words": "...", "first": "...", "then": "...", "question": "..."}}}} or {{"condition": null}}"""
CONNECTIVE = """Sentence: "{cmd}"
Is "{w}" used here to give a condition (like "if" or "whenever": one thing happens only if or after the other), to describe two things happening together (like "while"), or to refer to something that already happened (like "what the wind blew off")? Answer with JSON only: {{"use": "condition" or "together" or "past"}}"""


def _norm(x):
    return re.sub(r"[^a-z0-9 ]", " ", x.lower()).split()


def when_split(scene, cmd):
    """the condition as parts of the command itself; the program checks every part is the command's own words:
    no introducing word, or one that means 'at the same time' -> no condition; the command orders X itself iff it says more
    than the condition and what follows it"""
    c = chat_json(WHEN_COPY.format(scene=scene, cmd=cmd), 250).get("condition")
    if not c or not c.get("question"):
        return "no clause"                              # no condition clause at all
    nc = " ".join(_norm(cmd))
    cw, th, fi = (" ".join(_norm(c.get(k) or "")) for k in ("condition_words", "then", "first"))
    if not cw or not th or cw not in nc or th not in nc or cw in th or th in cw:
        return None                                     # not the command's own words
    qw = set(_norm(c["question"]))
    intro = []
    for w in cw.split():
        if w in qw:
            break
        intro.append(w)
    if not intro:
        return None                                     # nothing introduces it: a description, not a condition
    if chat_json(CONNECTIVE.format(cmd=cmd, w=" ".join(intro)), 30).get("use") != "condition":
        return None                                     # "as" / "while": things happening together
    rest = nc
    for part in (cw, th):
        rest = rest.replace(part, " ")
    rest = " ".join(rest.split())
    orders = bool(fi and fi in nc and cw not in fi)
    if not orders and rest:                             # words besides the condition and what follows it: do they order something?
        orders = chat_json(f'Words from a command to a video generator: "{rest}"\nDo these words order something to happen in the scene? '
                           f'Answer with JSON only: {{"answer": "yes" or "no"}}', 30).get("answer") == "yes"
    return dict(question=c["question"].strip(), answer="yes", later=not orders, then=c["then"].strip(), first=c.get("first") or "")


def when_of(scene, cmd):
    """the trigger of a command: None (acts now) or {question, answer, later}. The copy parse decides; where it finds no
    condition, the direct question may still find a rule for later (it never calls a description a rule, but misses rules
    the copy parse catches) unless the copy parse saw the command order the condition itself"""
    for _ in range(3):
        try:
            w = when_split(scene, cmd)
            if w == "no clause":
                return None
            if w:
                return w
            for _ in range(3):
                try:
                    c = chat_json(WHEN.format(scene=scene, cmd=cmd), 200).get("condition")
                    if c and c.get("question") and c.get("answer") == "yes" and c.get("made_true_by") == "later":
                        return dict(question=c["question"].strip(), answer="yes", later=True)
                    return None
                except Exception:
                    pass
            return None
        except Exception:
            continue
    return None


def merge_stages(steps):
    """a new step only where ANOTHER variable changes: consecutive steps acting on the same variables (stages of one process)
    become one step - the generator draws the process, the program only records the states of distinct things"""
    out = []
    for st in steps:
        prev = out[-1] if out else None
        same = (set(st["acts_on"]) <= set(prev["acts_on"]) if (prev is not None and st["acts_on"] and prev["acts_on"])
                else prev is not None and not st["acts_on"] and not prev["acts_on"])   # no program variable: nothing to tell apart
        if same and prev["sentence"] and st["sentence"]:
            sen = prev["sentence"] if st["sentence"] == prev["sentence"] else prev["sentence"].rstrip(".") + "; " + st["sentence"][0].lower() + st["sentence"][1:]
            out[-1] = dict(sentence=sen, acts_on=prev["acts_on"], result=st["result"], guard=st["guard"],
                           duration=min(6.0, prev["duration"] + st["duration"]), merged=prev.get("merged", 1) + 1)
        else:
            out.append(dict(st))
    return out


def plan(scene, cmd, code_lines, vars_):
    when = when_of(scene, cmd)
    note = ""
    if when and when["later"]:
        note = (f'\nThe condition ("{when["question"]}") is NOT made true by this command; the program waits for it. Plan only what '
                f'happens once it holds, and never show the condition itself.')
    if when and when["later"] and when.get("then"):
        cmd = when["then"][0].upper() + when["then"][1:]   # the waiting step holds the condition; the planner sees only what follows
    note += CODE_RULE
    q = PROMPT.format(scene=scene, cmd=cmd, note=note, code="; ".join(code_lines) or "(none)", vars=", ".join(vars_) or "(none)")
    err = None
    for _ in range(3):
        try:
            js = chat_json(q, 900)
            steps = []
            for s in js["steps"][:3]:
                g = s.get("guard") or {}
                if not (g.get("question") and g.get("answer") in ("yes", "no")):
                    continue
                steps.append(dict(sentence=s["sentence"].strip(), acts_on=[v for v in s.get("acts_on", []) if v in vars_],
                                  result=s.get("result", "").strip(), guard=dict(question=g["question"].strip(), answer=g["answer"]),
                                  duration=max(0.75, min(8.0, float(s.get("duration", 2.0))))))
            if not steps:
                raise ValueError("no valid step")
            steps = merge_stages(steps)
            if when and when["later"]:              # a rule for later: the program first only waits for the condition
                steps = [dict(sentence="", acts_on=[], result="(condition)", guard=dict(question=when["question"], answer=when["answer"]),
                              duration=0.75)] + steps[:2]
            moves = sorted({v for s in steps for v in s["acts_on"]})
            return dict(steps=steps, when=when, moves=moves, after={k: v.strip() for k, v in (js.get("after") or {}).items() if k in vars_ and v})
        except Exception as ex:
            err = ex
    print("plan failed:", cmd, err, flush=True)
    return None


if __name__ == "__main__":
    out = {}
    for s, k, cmd, lines, vars_ in program_inputs(json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))):
        p = plan(s["scene"], cmd, lines, vars_)
        if p:
            out[f"{s['id']}/{k}"] = p
            print(s["id"], k, len(p["steps"]), "|", " -> ".join(f"{st['sentence'][:60]} [{st['guard']['question']}]" for st in p["steps"]), flush=True)
    json.dump(out, open(sys.argv[3], "w"), indent=1)
