"""Effect plan (agent side). When a command arrives, the agent reasons about how it unfolds and decides what the generator is
told and when the world state is handed over:
  duration  realistic seconds until the result is complete (0.75-8)
  sentence  ONE sentence that describes the whole action while it runs (for anything that moves: the direction relative to
            the frame, e.g. "walks to the right edge of the frame and out of view")
  moves     the program variables that change place or leave during the action (their memory must not pin them)
  after     for every variable that is created or changed and stays in view: one sentence for how it is from then on
  done      a yes/no question about the frame that is true once the action is complete, with that answer (e.g. leaving:
            "Is there a red fox anywhere in the image?" -> "no"); null when nothing moves

  python -m agent.plan_effects <scripts.json> <programs_compiled.json> <out.json>"""
import json
import sys

from agent.llm import chat_json, program_inputs

PROMPT = """You control a video generator that renders a scene while a user gives commands. Plan how this command unfolds.

Scene now: "{scene}"
Command: "{cmd}"
World-state change as code (what happens): {code}
Variables in this change: {vars}

Think about the physical process (what moves, which way, how fast, where it ends), then answer with JSON only:
{{"duration": <seconds until the result is complete, realistic for this object and action, between 0.75 and 8>,
  "sentence": "<ONE sentence describing the action while it happens; name the object with its full description; for movement or
               leaving give the direction relative to the frame (left / right / top / bottom edge, toward or away from the camera)>",
  "moves": [<variables from the list above that change place or leave the view during the action>],
  "after": {{"<variable>": "<one sentence for how it is once the action is done and it is still in view: how it looks and where it is; a person or animal also gets a small natural ongoing behaviour in place (never say it stays still); an object or a part is described only by its still state>", ...}},
  "done": {{"question": "<yes/no question about one frame that is true once the action is complete>", "answer": "yes" or "no"}} or null}}
Rules: "after" only for variables that are still in view afterwards (not for ones that left or were removed); "done" is null
unless something moves or leaves; never mention anything new that the command does not bring; never write that something is
absent or missing except in the "done" question.
The code is what the world-state agent decided happens now: describe only what the code changes, about the concrete things it names (the command may also mention things that do not happen now, such as the branch of an "if" that does not apply); the sentence only says what is seen, never why. Every sentence describes what is seen while it happens, in the present tense, as a caption of the video; it is never an instruction to the video generator (not "Fade the sky ...", "Animate the leaves ...")."""


def plan(scene, cmd, code_lines, vars_):
    q = PROMPT.format(scene=scene, cmd=cmd, code="; ".join(code_lines) or "(none)", vars=", ".join(vars_) or "(none)")
    err = None
    for _ in range(3):
        try:
            js = chat_json(q, 500)
            d = max(0.75, min(8.0, float(js["duration"])))
            done = js.get("done")
            if done and not (isinstance(done, dict) and done.get("question") and done.get("answer") in ("yes", "no")):
                done = None
            return dict(duration=d, sentence=js["sentence"].strip(), moves=[m for m in js.get("moves", []) if m in vars_],
                        after={k: v.strip() for k, v in (js.get("after") or {}).items() if k in vars_ and v}, done=done)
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
            print(s["id"], k, p["duration"], p["moves"], "|", p["sentence"], "| after:", p["after"], "| done:", p["done"], flush=True)
    json.dump(out, open(sys.argv[3], "w"), indent=1)
