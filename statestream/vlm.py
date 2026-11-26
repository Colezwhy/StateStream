"""The agent's model: Qwen3-VL-8B behind an OpenAI-compatible vLLM server, and the frames it looks at.

  VLM_URL    chat-completions endpoint (default http://localhost:8011/v1/chat/completions)
  VLM_MODEL  served model name (default qwen3vl8b)

Yes / no questions are answered as P(answer) renormalised over the two answers, from the first generated token's top
log-probabilities (temperature 0)."""
import base64
import copy
import io
import math
import os

import requests
import torch

URL = os.environ.get("VLM_URL", "http://localhost:8011/v1/chat/completions")
MODEL = os.environ.get("VLM_MODEL", "qwen3vl8b")
THR = 0.7           # a check holds when P(expected answer) >= THR
K = 2               # looks in a row that settle a result


def _b64(im):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _p_first_token(r, a_post, a_pre):
    tops = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]

    def lp(ans):
        best = -30.0
        for t in tops:
            s = t["token"].strip().lower()
            if s and ans.lower().startswith(s):
                best = max(best, t["logprob"])
        return best
    return 1 / (1 + math.exp(lp(a_pre) - lp(a_post)))


def ask(img, question, a_post, a_pre):
    """P(a_post) for one image and a two-answer question"""
    r = requests.post(URL, json={"model": MODEL, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
                                 "messages": [{"role": "user", "content": [
                                     {"type": "image_url", "image_url": {"url": _b64(img)}},
                                     {"type": "text", "text": question}]}]}, timeout=60).json()
    return _p_first_token(r, a_post, a_pre)


def p_checks(img, checks):
    """all checks [{q, a}] hold: the smallest P(expected answer)"""
    return min(ask(img, c["q"] + " Answer with exactly one word: yes or no.", c["a"], "no" if c["a"] == "yes" else "yes")
               for c in checks)


def p_text(question):
    """P(yes) of a text-only yes / no question"""
    try:
        r = requests.post(URL, json={"model": MODEL, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
                                     "messages": [{"role": "user", "content": question}]}, timeout=120).json()
        tops = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    except Exception:
        return 1.0
    lp = lambda a: max([t["logprob"] for t in tops if t["token"].strip() and a.startswith(t["token"].strip().lower())] + [-30.0])
    return 1 / (1 + math.exp(lp("no") - lp("yes")))


def line(prompt, max_tokens=200):
    """the first line of a text-only completion (temperature 0); "" if the call fails"""
    try:
        r = requests.post(URL, json={"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
                                     "messages": [{"role": "user", "content": prompt}]}, timeout=120).json()
        return r["choices"][0]["message"]["content"].strip().strip('"').split("\n")[0].strip()
    except Exception:
        return ""


def image_line(img, prompt, max_tokens=60):
    """a short completion about one image (temperature 0); "" if the call fails"""
    try:
        r = requests.post(URL, json={"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _b64(img)}}, {"type": "text", "text": prompt}]}]}, timeout=120).json()
        return r["choices"][0]["message"]["content"].strip().strip('"').strip()
    except Exception:
        return ""


def chat(prompt, max_tokens):
    """one text-only completion (temperature 0)"""
    r = requests.post(URL, json={"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
                                 "messages": [{"role": "user", "content": prompt}]}, timeout=120).json()
    return r["choices"][0]["message"]["content"]


# The agent looks at the video exactly as it is written: a second VAE decodes the rollout causally, latent by latent, and
# its frames are also the output video (no second decode).
VIEW = dict(vae=None, n=0, frames=[])


def view_reset(pipe):
    if VIEW["vae"] is None:
        VIEW["vae"] = copy.deepcopy(pipe.vae)
    VIEW["vae"].model.clear_cache()
    VIEW["n"], VIEW["frames"] = 0, []


def frame(pipe, output, i):
    """the last of latent i's frames, as in the video (PIL image)"""
    from PIL import Image
    while VIEW["n"] <= i:
        px = VIEW["vae"].decode_to_pixel(output[:, VIEW["n"]:VIEW["n"] + 1].to(torch.bfloat16), use_cache=True)[0]
        VIEW["frames"] += list(((px.float().clamp(-1, 1) * 0.5 + 0.5) * 255).byte().cpu())
        VIEW["n"] += 1
    return Image.fromarray(VIEW["frames"][4 * i].permute(1, 2, 0).numpy())


def video(output):
    """the whole rollout [1, T, 3, H, W] in [0, 1], from the agent's decoder"""
    frame(None, output, output.shape[1] - 1)
    return torch.stack(VIEW["frames"][:1 + 4 * (output.shape[1] - 1)])[None].float().add(0.5).div(255.0)
