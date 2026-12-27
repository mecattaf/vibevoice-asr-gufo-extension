"""Differential test of src/dots/{prompt,selector,transcript}.cpp against the
dots.scribe Python (Apache-2.0, studio-dots-ai). Run with the reference venv
(`python -I`): diff_tm2s.py <layout|prompt|transcript|selector> <count> <seed>
<runner> where <runner> is a command that takes the case lines on stdin and
prints the C++ results, one line per case (see the *_test.cpp diff modes).
Needs DOTS_SCRIBE_SRC (the upstream src dir) and the two checkpoint dirs."""
import json, math, os, random, subprocess, sys
import numpy as np

sys.path.insert(0, os.environ["DOTS_SCRIBE_SRC"])
MINI = os.environ["GUFO_DOTS_MINI_MODEL"]
OMNI = os.environ["GUFO_DOTS_OMNI_MODEL"]
M64 = (1 << 64) - 1


def fnv(ids):
    h = 1469598103934665603
    for i in ids:
        h = ((h ^ i) * 1099511628211) & M64
    return h


def run(runner, lines):
    out = subprocess.run(runner, input="\n".join(lines) + "\n", capture_output=True, text=True, shell=True)
    if out.returncode:
        sys.exit("runner failed: " + out.stderr[-2000:])
    got = out.stdout.splitlines()
    if len(got) != len(lines):
        sys.exit(f"runner returned {len(got)} lines for {len(lines)} cases: " + out.stderr[-500:])
    return got


def report(name, ok, bad, shown):
    print(f"{name}: {ok + len(bad)} cases, {len(bad)} mismatches")
    for b in bad[:shown]:
        print("  MISMATCH", b)
    return len(bad)


def samples_list(rng, n):
    out = []
    for _ in range(n):
        k = rng.random()
        if k < 0.5:
            out.append(rng.randint(160, 16000 * 1200))
        elif k < 0.8:
            out.append(160 * rng.randint(1, 120000) + rng.choice([0, 0, 1, 159, 80]))
        else:
            out.append(rng.randint(160, 16000 * 12))
    # whole seconds and multiples of two seconds are the exact-boundary cases
    out += [16000 * s + d for s in (1, 2, 3, 4, 5, 8, 10, 20, 30, 60, 600, 1200) for d in (0, 1, 159, 160, -160)]
    return [x for x in out if x >= 160]


def layout_cases(args):
    from dots_scribe.mini import audio_span
    from dots_scribe.time_markers import AUDIO_PAD_TOKEN, time_marker_layout
    n, seed, runner = int(args[0]), int(args[1]), args[2]
    rng = random.Random(seed)
    cases = [("mini", s) for s in samples_list(rng, n)] + [("omni", s) for s in samples_list(rng, n)]
    got = run(runner, [f"{f} {s}" for f, s in cases])
    bad, ok = [], 0
    for (fam, s), line in zip(cases, got):
        frames = s // 160
        if fam == "mini":
            span, slots = audio_span(frames)
            pos, layout, n_pad = 0, [], 0
            import re
            for m in re.finditer(r"(?:%s)|\d+" % re.escape(AUDIO_PAD_TOKEN), span):
                if m.group(0) == AUDIO_PAD_TOKEN:
                    n_pad += 1
                else:
                    layout.append((n_pad, m.group(0)))
        else:
            slots = (frames // 100) * 13 + ((frames % 100 + 7) // 8)
            layout = time_marker_layout(slots, float(s) / 16000.0)
        want = " ".join([str(slots)] + [f"{o}:{t}" for o, t in layout])
        have = line.split(" | ")[0]
        if want == have:
            ok += 1
        else:
            bad.append((fam, s, want[:80], have[:80]))
    return report("layout", ok, bad, 10)


def prompt_cases(args):
    from dots_scribe.mini import chat_prompt, audio_span
    from dots_scribe.time_markers import AUDIO_PAD_TOKEN, insert_time_markers_into_ids
    from dots_scribe.prompts import load_prompts
    from transformers import AutoTokenizer
    n, seed, runner = int(args[0]), int(args[1]), args[2]
    rng = random.Random(seed)
    tm = AutoTokenizer.from_pretrained(MINI)
    to = AutoTokenizer.from_pretrained(OMNI)
    to.chat_template = json.load(open(OMNI + "/chat_template.json"))["chat_template"]
    system, user = load_prompts()
    cases = [("mini", s) for s in samples_list(rng, n)[:n]] + [("omni", s) for s in samples_list(rng, n)[:n]]
    got = run(runner, [f"{f} {s}" for f, s in cases])
    bad, ok = [], 0
    for (fam, s), line in zip(cases, got):
        frames = s // 160
        slots = (frames // 100) * 13 + ((frames % 100 + 7) // 8)
        if fam == "mini":
            span, slots = audio_span(frames)
            ids = tm(chat_prompt(span), add_special_tokens=False).input_ids
        else:
            conv = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "text", "text": user}, {"type": "audio", "audio": "x"}]}]
            text = to.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            text = text.replace("<|audio_pad|>", "<|audio_placeholder|>" * slots, 1).replace("<|audio_placeholder|>", "<|audio_pad|>")
            ids = to(text, add_special_tokens=False).input_ids
            ids, _ = insert_time_markers_into_ids(ids, float(s) / 16000.0, to, 2.0, "seconds")
        want = f"{len(ids)} {fnv(ids)}"
        have = line.split(" | ")[1] if " | " in line else "none"
        if want == have:
            ok += 1
        else:
            bad.append((fam, s, want, have))
    return report("prompt ids", ok, bad, 10)


WORDS = ["hello", "你好", "ok", "the", "é", "a b", "x\\n", "\\\"q\\\"", "\\u00e9", "ß", "  ", "　", " z", "0"]


def rand_doc(rng, duration):
    segs = []
    t = 0.0
    for _ in range(rng.randint(0, 6)):
        t += rng.random() * duration / 6
        s = round(t + rng.choice([0, 0.005, 0.015, 0.025, -0.005]), rng.choice([2, 3, 4]))
        e = s + rng.choice([0.004, 0.005, 0.01, 0.5, rng.random() * 3, -0.5])
        text = "".join(rng.choice(WORDS) for _ in range(rng.randint(0, 3)))
        seg = {"speaker": rng.choice(["speaker_0", "speaker_1", " speaker_2 ", "bob", "", None, 3]),
               "start_s": s, "end_s": e, "text": text}
        for k in list(seg):
            if rng.random() < 0.04:
                del seg[k]
        if rng.random() < 0.05:
            seg["start"], seg["end"] = seg.pop("start_s", 1.0), seg.pop("end_s", 2.0)
        if rng.random() < 0.05:
            seg["start_s"] = rng.choice(["1.5", " 2 ", "abc", None, True, "1e2", "nan", 1e999, "1_0"])
        if rng.random() < 0.03:
            seg["text"] = rng.choice([None, 5, [], " "])
        segs.append(seg)
    if rng.random() < 0.1:
        segs.append(rng.choice([1, "x", None, [], {}]))
    doc = {"speaker_count": len(segs), "segments": segs}
    if rng.random() < 0.05:
        doc = rng.choice([[], {"segments": 3}, {"x": 1}, segs, "str", {"segments": {}}])
    raw = json.dumps(doc, ensure_ascii=rng.random() < 0.5, allow_nan=True)
    if rng.random() < 0.05:
        raw = rng.choice([raw + " junk", raw[: len(raw) // 2], "  " + raw + "\n", raw.replace('"text"', '"text"', 1)])
    return raw


def transcript_cases(args):
    from dots_scribe.mini import checked_result
    n, seed, runner = int(args[0]), int(args[1]), args[2]
    rng = random.Random(seed)
    cases = []
    for _ in range(n):
        d = rng.choice([rng.random() * 20, rng.randint(1, 600) + rng.random(), 3.0, 10.0, 0.5])
        cases.append((rand_doc(rng, d), d))
    got = run(runner, [json.dumps({"raw": r, "duration": d}) for r, d in cases])
    bad, ok, errs = [], 0, 0
    for (raw, d), line in zip(cases, got):
        try:
            res = checked_result(raw, d, "m")
            want = "OK %d" % len(res.segments) + "".join(
                " %.17g %.17g %s %s" % (s.start_s, s.end_s, s.speaker, s.text.encode().hex()) for s in res.segments)
        except Exception:
            want = "ERR"
            errs += 1
        if want == line.replace("  ", " ") or want == line:
            ok += 1
        else:
            bad.append((raw[:200], d, want[:150], line[:150]))
    print("  (of which", errs, "upstream errors,", len(cases) - errs, "accepted)")
    return report("transcript", ok, bad, 12)


def mix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def logits_for(seed, step, script, vocab, idx):
    with np.errstate(over="ignore"):
        base = mix(np.uint64(seed)) + np.uint64(step) * np.uint64(0xD1B54A32D192ED03)
        u = mix(base + idx) >> np.uint64(40)
    v = u.astype(np.float32) / np.float32(16777216.0) * np.float32(4.0) - np.float32(2.0)
    if script >= 0:
        v[script] += np.float32(10.0)
    return v


def selector_cases(args):
    import torch
    from transformers import AutoTokenizer, LogitsProcessorList
    from dots_scribe.mini_decoding import TextGuard, _SCHEMA
    import xgrammar as xgr
    n, seed, runner = int(args[0]), int(args[1]), args[2]
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(MINI)
    vocab = json.load(open(MINI + "/config.json"))
    vocab = (vocab.get("thinker_config") or vocab)["text_config"]["vocab_size"]
    stops = [151643, 151645]
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab, stop_token_ids=stops)
    grammar = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(_SCHEMA), any_whitespace=False, separators=(",", ":"))
    idx = np.arange(vocab, dtype=np.uint64)
    loop_words = ["the cat", " and", "ha", " yes", "你好", "\\n", "a", " ok."]
    cases = []
    for c in range(n):
        segs = []
        for _ in range(rng.randint(1, 5)):
            w = rng.choice(loop_words)
            text = (w * rng.choice([1, 2, 5, 30])) + rng.choice(["", " tail", "é\\\"x"])
            segs.append('{"speaker":"speaker_%d","start_s":%s,"end_s":%s,"text":"%s"}' % (
                rng.choice([0, 1, 9, 10, 99]), rng.choice(["0", "1.5", "-2", "3e2", "0.25", "10.125"]),
                rng.choice(["2", "4.75", "1E+3", "7"]), text))
        if rng.random() < 0.3 and len(segs) >= 1:
            segs = [segs[0]] * rng.randint(3, 7)  # repeated whole segments
        doc = '{"speaker_count":%d,"segments":[%s]}' % (rng.randint(0, 3), ",".join(segs))
        if rng.random() < 0.5:  # adversarial mutation of the script
            pos = rng.randrange(len(doc))
            doc = doc[:pos] + rng.choice(['"', "{", "}", ",", " ", "\\", "01", "x", "é", "-", ".", "e", ":"]) + doc[pos + rng.randint(0, 2):]
        ids = tok(doc, add_special_tokens=False).input_ids
        if rng.random() < 0.8:
            ids.append(stops[1])
        policy = rng.choice([(1, 1)] * 6 + [(1, 0), (0, 1), (0, 0)])
        steps = len(ids) + rng.choice([0, 3, 20])
        cases.append((rng.randrange(1 << 30), min(steps, 600), policy, ids))
    got = run(runner, ["%d %d %d %d %s" % (s, st, p[0], p[1], ",".join(map(str, ids[:st]))) for s, st, p, ids in cases])
    stats = {"steps": 0, "penalized_steps": 0, "changed_by_processors": 0}
    bad, ok, finished, penal = [], 0, 0, 0
    for (s, st, (g, x), ids), line in zip(cases, got):
        procs = ([TextGuard(tok)] if g else []) + ([xgr.contrib.hf.LogitsProcessor(grammar)] if x else [])
        inp = torch.tensor([[11, 12, 13]])
        out = []
        for step in range(st):
            sc = torch.from_numpy(logits_for(s, step, ids[step] if step < len(ids) else -1, vocab, idx)).reshape(1, -1).clone()
            raw_top = int(torch.argmax(sc[0]))
            for p in procs:
                sc = p(inp, sc)
                if isinstance(p, TextGuard) and p.penalties():
                    stats["penalized_steps"] += 1
            t = int(torch.argmax(sc[0]))
            stats["steps"] += 1
            stats["changed_by_processors"] += t != raw_top
            out.append(t)
            inp = torch.cat([inp, torch.tensor([[t]])], dim=1)
            if t in stops:
                finished += 1
                break
        want = " ".join(map(str, out)) + " "
        if want == line + " " or want == line or want.strip() == line.strip():
            ok += 1
        else:
            first = next((i for i, (a, b) in enumerate(zip(want.split(), line.split())) if a != b), None)
            bad.append((s, (g, x), "first diff step", first, "want", want.split()[first] if first is not None and first < len(want.split()) else None, "have", line.split()[first] if first is not None and first < len(line.split()) else line[-20:]))
    print("  (", finished, "cases ended on a stop token;", stats, ")")
    return report("selector", ok, bad, 12)


if __name__ == "__main__":
    mode = sys.argv[1]
    f = {"layout": layout_cases, "prompt": prompt_cases, "transcript": transcript_cases, "selector": selector_cases}[mode]
    sys.exit(1 if f(sys.argv[2:]) else 0)
