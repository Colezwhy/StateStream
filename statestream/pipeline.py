"""LongLive-1.3B (Wan2.1-T2V-1.3B + LongLive weights, LoRA merged), run with LongLive's interactive causal pipeline:
blocks of 3 latents, a 3-latent sink + 12-latent local window, KV re-cache at every prompt switch.

  TEMPACT_ROOT   a clone of https://github.com/jingw193/TempAct (commit 8309684); its `self_forcing/` package holds the
                 LongLive interactive pipeline and configs we use unchanged
  LONGLIVE_CKPT  folder with models/longlive_base.pt and models/lora.pt (https://huggingface.co/Efficient-Large-Model/LongLive-1.3B)
  WAN_CKPT       folder of Wan2.1-T2V-1.3B (text encoder, VAE; https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)"""
import os
import sys

import torch


def build():
    root = os.environ["TEMPACT_ROOT"]
    sys.path.insert(0, root)
    import peft
    from omegaconf import OmegaConf
    import self_forcing.longlive_wan_wrapper as LW
    import self_forcing.wan_wrapper as SW
    from self_forcing.interactive_causal_pipeline import InteractiveCausalInferencePipeline
    from self_forcing.lora_utils import configure_lora_for_model
    LW.WAN2_1_CHECKPOINT = SW.WAN2_1_CHECKPOINT = os.environ["WAN_CKPT"]
    ck = os.environ["LONGLIVE_CKPT"]
    cfg = OmegaConf.merge(OmegaConf.load(f"{root}/self_forcing/config/default_config.yaml"),
                          OmegaConf.load(f"{root}/self_forcing/config/longlive_interactive_inference.yaml"))
    pipe = InteractiveCausalInferencePipeline(cfg, device="cuda")
    sd = torch.load(f"{ck}/models/longlive_base.pt", map_location="cpu")
    pipe.generator.load_state_dict({k.replace("_fsdp_wrapped_module.", ""): v for k, v in sd["generator"].items()})
    pipe.generator.model = configure_lora_for_model(pipe.generator.model, model_name="generator",
                                                    lora_config=cfg.adapter, is_main_process=True)
    lora = torch.load(f"{ck}/models/lora.pt", map_location="cpu")
    peft.set_peft_model_state_dict(pipe.generator.model, lora["generator_lora"] if "generator_lora" in lora else lora)
    pipe.generator.model = pipe.generator.model.merge_and_unload()
    dt = torch.bfloat16
    pipe = pipe.to(dtype=dt)
    pipe.generator.to(device="cuda", dtype=dt)
    pipe.vae.to(device="cuda")
    pipe.text_encoder.to(device="cuda", dtype=dt)
    pipe.text_encoder.eval()
    return pipe
