"""Text-only calls to the agent model (Qwen3-VL-8B behind vLLM, see statestream/vlm.py for VLM_URL / VLM_MODEL)."""
import json
import os
import re

import requests

URL = os.environ.get("VLM_URL", "http://localhost:8011/v1/chat/completions")
MODEL = os.environ.get("VLM_MODEL", "qwen3vl8b")


def chat(prompt, max_tokens, timeout=180):
    r = requests.post(URL, json={"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
                                 "messages": [{"role": "user", "content": prompt}]}, timeout=timeout).json()
    return r["choices"][0]["message"]["content"]


def chat_json(prompt, max_tokens, timeout=180):
    """the first {...} of the answer, parsed"""
    return json.loads(re.search(r"\{.*\}", chat(prompt, max_tokens, timeout), re.S).group(0))


def program_inputs(scripts, compiled):
    """(script, k, command, program lines, variables) per command, as the planners see them: the command the world-state
    agent resolved, the lines its program appends (no verify), the variables they touch"""
    code = {(c["id"], c["k"]): c for c in compiled}
    for s in scripts:
        for k, e in enumerate(s["events"]):
            c = code.get((s["id"], k), {})
            ops = [o for o in c.get("ops", []) if o[0] not in ("verify",)]
            lines = [" ".join(str(x) for x in o).strip() for o in ops if o[0] != "name"]
            vars_ = sorted({o[1] for o in ops if o[0] in ("create", "set", "move", "del", "act", "name")})
            yield s, k, c.get("cmd_resolved") or e["cmd"], lines, vars_
