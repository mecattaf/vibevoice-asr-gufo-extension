"""Shared helpers for the dots.scribe reference oracle (CPU, Transformers).

Fixture contract (all float32 unless noted), per clip NN in {10, 30}:
  clipNN_pcm            [samples]        exact 16 kHz mono samples fed to the model
  clipNN_mel            [128, frames]    WhisperFeatureExtractor output, float32
  clipNN_conv           [slots, d_model] audio tower conv2d x3 + conv_out, before
                                         the sinusoid positional embedding
  clipNN_conv_pos       [slots, d_model] the same plus positional embedding
  clipNN_audio_features [slots, hidden]  audio tower output (after proj2)
  clipNN_prompt_ids     [n] int64        full prompt incl. TM2S markers
  clipNN_first_logits   [vocab]          logits at the last prompt position
  clipNN_greedy_ids     [m] int64        plain greedy continuation (stop id kept)
  clipNN_result.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def cut_clip(audio_path, start_s, seconds):
    wav, rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if rate != SAMPLE_RATE:
        import librosa

        wav = librosa.resample(wav, orig_sr=rate, target_sr=SAMPLE_RATE)
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    a = int(round(start_s * SAMPLE_RATE))
    return wav[a : a + int(seconds * SAMPLE_RATE)].copy()


def save(directory, name, array):
    np.save(Path(directory) / f"{name}.npy", np.ascontiguousarray(array))


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
