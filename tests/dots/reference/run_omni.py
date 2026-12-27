"""dots.scribe 30B (Qwen3-Omni-MoE thinker) oracle: Transformers, BF16, CPU.

Loads only the thinker (audio tower + text model + lm_head; the vision tower and
any talker are never materialized) and uses upstream dots_scribe for the prompt
layout (chat template + TM2S markers); the input building follows
dots_scribe/hf_runtime.py (Apache-2.0, dots.scribe team). Set PYTHONPATH to the
upstream src dir.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from common import cut_clip, dump_json, log, save


def load_thinker(path, dtype, io_threads):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    cfg = AutoConfig.from_pretrained(path).thinker_config
    cfg._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Qwen3OmniMoeThinkerForConditionalGeneration._from_config(cfg, dtype=dtype)
    model.eval()
    shards = sorted(Path(path).glob("model-*.safetensors"))
    loaded = []

    def load_shard(shard):
        n = 0
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith("thinker.") or key.startswith("thinker.visual."):
                    continue
                name = key[len("thinker."):]
                set_module_tensor_to_device(model, name, "cpu", value=f.get_tensor(key).to(dtype))
                n += 1
        log("shard", shard.name, n, "tensors")
        return n

    with ThreadPoolExecutor(io_threads) as pool:
        loaded = list(pool.map(load_shard, shards))
    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"
               and not n.startswith("visual.")]
    assert not missing, missing[:5]
    return model, cfg, sum(loaded)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=5.0)
    ap.add_argument("--clips", type=int, nargs="+", default=[10, 30])
    ap.add_argument("--max-new", type=int, default=1200)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--io-threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, args.dtype)

    from transformers import AutoProcessor

    from dots_scribe.prompts import load_prompts
    from dots_scribe.time_markers import insert_time_markers_into_ids

    t0 = time.time()
    thinker, cfg, ntensors = load_thinker(args.model, dtype, args.io_threads)
    log("loaded", ntensors, "tensors in", round(time.time() - t0, 1), "s")
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    stop = []
    for cand in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id,
                 tok.convert_tokens_to_ids("<|endoftext|>")):
        if isinstance(cand, int) and cand >= 0 and cand not in stop:
            stop.append(cand)
    log("stop ids", stop)
    tower = thinker.audio_tower
    cap = {}
    hook = tower.conv_out.register_forward_hook(lambda m, i, o: cap.__setitem__("conv_out", o.detach()))
    window = tower.n_window * 2

    def conv_len(n):
        n = (n - 1) // 2 + 1
        n = (n - 1) // 2 + 1
        return (n - 1) // 2 + 1

    system, user = load_prompts()

    # Text-only decoder fixture.
    text_prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWrite one short sentence about the sea.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    ids = tok(text_prompt, add_special_tokens=False, return_tensors="pt").input_ids
    with torch.inference_mode():
        t1 = time.time()
        res = thinker.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=32,
            min_new_tokens=32, do_sample=False, eos_token_id=stop, pad_token_id=stop[0],
            output_scores=True, return_dict_in_generate=True,
        )
    gen = res.sequences[0, ids.shape[1]:]
    save(out, "text_prompt_ids", ids[0].numpy().astype(np.int64))
    save(out, "text_first_logits", res.scores[0][0].float().numpy())
    save(out, "text_greedy_ids", gen.numpy().astype(np.int64))
    log("text-only", round(time.time() - t1, 1), "s:", tok.decode(gen))

    for seconds in args.clips:
        name = f"clip{seconds:02d}"
        pcm = cut_clip(args.audio, args.start, seconds)
        duration = len(pcm) / 16000.0
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user},
                                          {"type": "audio", "audio": pcm}]},
        ]
        prompt_text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = processor(
            text=[prompt_text], audio=[pcm], return_tensors="pt",
            audio_kwargs={"truncation": False, "padding": False, "return_attention_mask": True},
        )
        raw = inputs["input_ids"][0].tolist()
        marked, layout = insert_time_markers_into_ids(raw, duration_s=duration, tokenizer=tok,
                                                      interval_s=2.0, marker_format="seconds")
        input_ids = torch.tensor([marked], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        feats = inputs["input_features"]
        fmask = inputs["feature_attention_mask"]
        frames = int(fmask.sum())
        slots = int((input_ids == cfg.audio_token_id).sum())
        kw = dict(input_features=feats.to(dtype=dtype), feature_attention_mask=fmask)
        with torch.inference_mode():
            t1 = time.time()
            audio = thinker.get_audio_features(**kw).float()
            chunks = cap["conv_out"].float()  # [chunk, t, d]
            lens, left = [], frames
            while left > 0:
                lens.append(conv_len(min(left, window)))
                left -= window
            pos = tower.positional_embedding.positional_embedding[: chunks.shape[1]].float()
            conv = torch.cat([chunks[i, :n] for i, n in enumerate(lens)])
            conv_pos = torch.cat([chunks[i, :n] + pos[:n] for i, n in enumerate(lens)])
            assert conv.shape[0] == slots == audio.shape[0], (conv.shape, slots, audio.shape)
            log(name, "frames", frames, "slots", slots, "markers", len(layout),
                "prompt", input_ids.shape[1], "tower", round(time.time() - t1, 1), "s")
            t2 = time.time()
            res = thinker.generate(
                input_ids=input_ids, attention_mask=mask, **kw, max_new_tokens=args.max_new,
                do_sample=False, eos_token_id=stop, pad_token_id=stop[0],
                output_scores=True, return_dict_in_generate=True,
            )
            gen_s = time.time() - t2
        seq = res.sequences[0, input_ids.shape[1]:].tolist()
        first = res.scores[0][0].float()
        text = tok.decode([i for i in seq if i not in stop], skip_special_tokens=True)
        save(out, f"{name}_pcm", pcm)
        save(out, f"{name}_mel", feats[0].numpy().astype(np.float32))
        save(out, f"{name}_conv", conv.numpy())
        save(out, f"{name}_conv_pos", conv_pos.numpy())
        save(out, f"{name}_audio_features", audio.numpy())
        save(out, f"{name}_prompt_ids", input_ids[0].numpy().astype(np.int64))
        save(out, f"{name}_first_logits", first.numpy())
        save(out, f"{name}_greedy_ids", np.array(seq, dtype=np.int64))
        result = {
            "family": "omni", "dtype": args.dtype, "clip_seconds": seconds,
            "start_seconds": args.start, "samples": int(pcm.shape[0]), "frames": frames,
            "audio_slots": slots, "markers": len(layout), "prompt_tokens": int(input_ids.shape[1]),
            "first_token": int(first.argmax()),
            "plain": {"ids": len(seq), "stopped": bool(seq and seq[-1] in stop), "text": text,
                      "seconds": round(gen_s, 1)},
        }
        try:
            from dots_scribe.schema import parse_scribe_json
            result["parsed"] = json.loads(parse_scribe_json(
                text, duration_s=duration, finish_reason="stop", model="omni").to_json(compact=True))
        except Exception as exc:  # noqa: BLE001
            result["parse_error"] = repr(exc)
        dump_json(out / f"{name}_result.json", result)
        log(name, json.dumps(result, ensure_ascii=False)[:800])
        if seconds == args.clips[0]:
            (out / "READY").write_text("first clip written\n")
    (out / "READY").write_text("all clips written\n")


if __name__ == "__main__":
    main()
