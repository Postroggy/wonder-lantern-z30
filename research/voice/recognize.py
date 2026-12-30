# SPDX-License-Identifier: LicenseRef-Wonder-Lantern-Community-2.0
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""Decide only after receiving one complete utterance."""

from dataclasses import dataclass
import json
import unicodedata

from .data import COMMANDS, LABELS, features
from .network import classify, load, scores


def command(text):
    phrase = ''.join(unicodedata.normalize('NFKC', text).split())
    if phrase.endswith(('.', '。', ',', '!')):
        phrase = phrase[:-1]
    return COMMANDS.get(phrase, 0)


@dataclass(frozen=True)
class Recognition:
    small: str
    margin: int
    transcript: str | None
    asr: str | None
    consensus: str


class Recognizer:
    def __init__(self, path):
        self.layers = load(path / 'model.npz')
        config = json.loads((path / 'training.json').read_text(encoding='utf-8'))
        if config.get('commands') != COMMANDS:
            raise ValueError('model vocabulary mismatch')
        self.margin = config['margin']
        if type(self.margin) is not int or not 1 <= self.margin <= 0xFFFFFFFF:
            raise ValueError('invalid recognition margin')

    def decide(self, pcm, baseline=None):
        x = features(pcm)
        small, gap = LABELS[0], 0
        if x.any():
            logits = scores(x[None], self.layers)
            top = sorted(map(int, logits[0]))
            gap = top[-1] - top[-2]
            small = LABELS[int(classify(logits, self.margin)[0])]
        if baseline is None:
            return Recognition(small, gap, None, None, LABELS[0])
        text = baseline.transcribe(pcm)
        asr = LABELS[command(text)]
        return Recognition(small, gap, text, asr, asr if small == asr else LABELS[0])
