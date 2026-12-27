"""dots.scribe-mini oracle: Transformers (qwen-asr 0.0.6 backend), BF16, CPU.

Uses upstream dots_scribe (mini.py, mini_decoding.py) for prompt layout and the
grammar/loop guards. Set PYTHONPATH to the upstream src directory.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import cut_clip, dump_json, log, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=5.0)
    ap.add_argument("--clips", type=int, nargs="+", default=[10, 30])
    ap.add_argument("--max-new", type=int, default=1500)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--skip-guarded", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, args.dtype)

    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
        Qwen3ASRForConditionalGeneration,
    )
    from transformers import AutoTokenizer, WhisperFeatureExtractor

    from dots_scribe.mini import STOP_IDS, mini_prompt
    from dots_scribe.mini_decoding import processors

    tok = AutoTokenizer.from_pretrained(args.model)
    extractor = WhisperFeatureExtractor.from_pretrained(args.model)
    ckpt = Qwen3ASRForConditionalGeneration.config_class.from_pretrained(args.model)
    tc = ckpt.thinker_config.text_config
    if tc.rope_scaling is None:
        tc.rope_scaling = tc.rope_parameters
    t0 = time.time()
    net = Qwen3ASRForConditionalGeneration.from_pretrained(
        args.model, config=ckpt, dtype=dtype, attn_implementation="sdpa", use_safetensors=True
    ).eval().to(dtype=dtype)
    log("loaded", round(time.time() - t0, 1), "s")
    thinker = net.thinker
    cfg = thinker.config
    tower = thinker.audio_tower

    cap = {}
    tower.conv_out.register_forward_hook(lambda m, i, o: cap.__setitem__("conv_out", o.detach()))

    def length_after_cnn(n):
        n = (n - 1) // 2 + 1
        n = (n - 1) // 2 + 1
        return (n - 1) // 2 + 1

    # Text-only decoder fixture (no audio).
    text_prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWrite one short sentence about the sea.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    ids = tok(text_prompt, add_special_tokens=False, return_tensors="pt").input_ids
    with torch.inference_mode():
        logits = thinker(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float()
        gen = net.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=32,
            min_new_tokens=32, do_sample=False, pad_token_id=STOP_IDS[0],
            eos_token_id=STOP_IDS,
        ).sequences[0, ids.shape[1]:]
    save(out, "text_prompt_ids", ids[0].numpy().astype(np.int64))
    save(out, "text_first_logits", logits.numpy())
    save(out, "text_greedy_ids", gen.numpy().astype(np.int64))
    log("text-only:", tok.decode(gen))

    for seconds in args.clips:
        name = f"clip{seconds:02d}"
        pcm = cut_clip(args.audio, args.start, seconds)
        feats = extractor(pcm, sampling_rate=16000, padding="longest", truncation=False,
                          return_attention_mask=True, return_tensors="pt")
        frames = int(feats.attention_mask.sum())
        prompt, slots = mini_prompt(frames)
        input_ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        assert int((input_ids == cfg.audio_token_id).sum()) == slots
        mask = torch.ones_like(input_ids)
        kw = dict(
            input_features=feats.input_features.to(dtype=dtype),
            feature_attention_mask=feats.attention_mask,
        )
        with torch.inference_mode():
            t1 = time.time()
            audio = thinker.get_audio_features(**kw).float()  # [slots, hidden]
            chunks = cap["conv_out"].float()  # [chunk, 13, d]
            lens = []
            left = frames
            while left > 0:
                lens.append(length_after_cnn(min(left, 100)))
                left -= 100
            conv = torch.cat([chunks[i, :n] for i, n in enumerate(lens)])
            pos = tower.positional_embedding.positional_embedding[: chunks.shape[1]].float()
            conv_pos = torch.cat([chunks[i, :n] + pos[:n] for i, n in enumerate(lens)])
            assert conv.shape[0] == slots == audio.shape[0], (conv.shape, slots, audio.shape)
            logits = thinker(input_ids=input_ids, attention_mask=mask, **kw).logits[0, -1].float()
            log(name, "frames", frames, "slots", slots, "prompt", input_ids.shape[1],
                "prefill", round(time.time() - t1, 1), "s")
            t2 = time.time()
            seq = net.generate(
                input_ids=input_ids, attention_mask=mask, **kw, max_new_tokens=args.max_new,
                do_sample=False, pad_token_id=STOP_IDS[0], eos_token_id=STOP_IDS,
            ).sequences[0, input_ids.shape[1]:].tolist()
            plain_s = time.time() - t2
            guarded = None
            if not args.skip_guarded:
                t3 = time.time()
                guarded = net.generate(
                    input_ids=input_ids, attention_mask=mask, **kw, max_new_tokens=args.max_new,
                    do_sample=False, pad_token_id=STOP_IDS[0], eos_token_id=STOP_IDS,
                    logits_processor=processors(tok, cfg.text_config.vocab_size, STOP_IDS),
                ).sequences[0, input_ids.shape[1]:].tolist()
                guarded_s = time.time() - t3
        save(out, f"{name}_pcm", pcm)
        save(out, f"{name}_mel", feats.input_features[0].numpy().astype(np.float32))
        save(out, f"{name}_conv", conv.numpy())
        save(out, f"{name}_conv_pos", conv_pos.numpy())
        save(out, f"{name}_audio_features", audio.numpy())
        save(out, f"{name}_prompt_ids", input_ids[0].numpy().astype(np.int64))
        save(out, f"{name}_first_logits", logits.numpy())
        save(out, f"{name}_greedy_ids", np.array(seq, dtype=np.int64))
        result = {
            "family": "mini", "dtype": args.dtype, "clip_seconds": seconds,
            "start_seconds": args.start, "samples": int(pcm.shape[0]), "frames": frames,
            "audio_slots": slots, "prompt_tokens": int(input_ids.shape[1]),
            "first_token": int(logits.argmax()),
            "plain": {"ids": len(seq), "stopped": bool(seq and seq[-1] in STOP_IDS),
                      "text": tok.decode([i for i in seq if i not in STOP_IDS]),
                      "seconds": round(plain_s, 1)},
        }
        if guarded is not None:
            save(out, f"{name}_greedy_ids_guarded", np.array(guarded, dtype=np.int64))
            result["guarded"] = {"ids": len(guarded), "stopped": bool(guarded and guarded[-1] in STOP_IDS),
                                 "text": tok.decode([i for i in guarded if i not in STOP_IDS]),
                                 "seconds": round(guarded_s, 1)}
        dump_json(out / f"{name}_result.json", result)
        log(name, json.dumps(result, ensure_ascii=False)[:600])
        if seconds == args.clips[0]:
            (out / "READY").write_text("first clip written\n")
    (out / "READY").write_text("all clips written\n")


if __name__ == "__main__":
    main()
