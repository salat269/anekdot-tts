#!/usr/bin/env python3
"""Озвучка анекдота клонированным голосом через локальный VoiceStudio.

Генерирует несколько дублей, выбирает лучший по распознаванию (parakeet),
вставляет паузу перед панчлайном (последнее предложение) и открывает результат.

Запуск (через venv VoiceStudio, там есть parakeet_mlx/soundfile/numpy):
  anekdot "Текст, | панчлайн" [-o имя] [-p копелян|масяк|ID] [-s 7,42,21] [--pause 0.8]
"""
import argparse
import difflib
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
import uuid

import numpy as np
import soundfile as sf

API = os.environ.get("VOICESTUDIO_API", "http://127.0.0.1:3900")
OUT_DIR = os.path.expanduser("~/Downloads/Копелян")
PROFILES = {
    "копелян": "1747bdd2",
    "масяк": "cd7442bf",
    "масяк-злой": "0934faae",
    "масяк-вась": "09ec11d6",
}
ACCENT = "́"
# Как распознавание коверкает «Штирлиц»: такие дубли штрафуются.
WATCH_BAD = {"штирлец", "штерлец", "штириц", "штерлиц"}
MARK = "|"  # метка места паузы в тексте: «...скачками, | но качки отстали»


HERE = os.path.dirname(os.path.realpath(__file__))


def auto_stress(text: str) -> str:
    """Ударения через RUAccent (stress.py в своём venv). Метку | не трогает."""
    r = subprocess.run(
        [os.path.join(HERE, ".venv/bin/python"), os.path.join(HERE, "stress.py")],
        input=text, capture_output=True, text=True,
    )
    if r.returncode != 0 or not r.stdout.strip():
        print("ударения: RUAccent не отработал, иду без них", file=sys.stderr)
        return text
    return r.stdout


def clean_text(text: str) -> str:
    """Убирает знак ударения над е/ё: модель читает такую е как твёрдую «э»."""
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"([еЕ])" + ACCENT, r"\1", text)
    return unicodedata.normalize("NFC", text)


def words(s: str) -> list[str]:
    s = unicodedata.normalize("NFD", s).replace(ACCENT, "")
    s = unicodedata.normalize("NFC", s).lower().replace("ё", "е")
    return re.findall(r"\w+", s)


def generate(text: str, profile_id: str, seed: int, path: str) -> None:
    boundary = uuid.uuid4().hex
    fields = {"text": text, "language": "Russian", "profile_id": profile_id, "seed": str(seed)}
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    ) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{API}/generate", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        f.write(r.read())


def score(expected: list[str], heard: list[str]) -> tuple[float, int]:
    """Похожесть по буквам без пробелов (слитые слова не штрафуются),
    штраф за коверкание «Штирлиц» (WATCH_BAD) и за лишний хвост после конца текста."""
    exp, got = "".join(expected), "".join(heard)
    sm = difflib.SequenceMatcher(None, exp, got, autojunk=False)
    ratio = sm.ratio()
    tail = sum(j2 - j1 for tag, i1, i2, j1, j2 in sm.get_opcodes()
               if tag == "insert" and i1 == len(exp))
    bad = sum(w in WATCH_BAD for w in heard)
    return ratio - 0.05 * bad - 0.02 * tail, bad


def word_starts(result) -> list[tuple[str, float]]:
    """Склеивает сабворд-токены parakeet в слова со временем начала."""
    out = []
    for s in result.sentences:
        for t in s.tokens:
            piece = t.text
            if piece.startswith(" ") or not out:
                out.append([piece, t.start])
            else:
                out[-1][0] += piece
    return [(w, t) for p, t in out for w in words(p)[:1]]


def pause_point(result, expected: list[str], mark_idx) -> tuple[float, str]:
    """Время начала панчлайна: слово после метки | или последнее предложение."""
    if mark_idx is None:
        last = result.sentences[-1]
        return last.start, last.text.strip()
    heard = word_starts(result)
    sm = difflib.SequenceMatcher(None, expected, [w for w, _ in heard], autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        if a <= mark_idx < a + n:
            j = b + (mark_idx - a)
            return heard[j][1], " ".join(w for w, _ in heard[j:j + 4])
    # слово после метки не распознано: берём ближайшее совпадение после него
    for a, b, n in sm.get_matching_blocks():
        if a > mark_idx and n:
            return heard[b][1], " ".join(w for w, _ in heard[b:b + 4])
    last = result.sentences[-1]
    return last.start, last.text.strip()


def insert_pause(path: str, start: float, total: float, out: str) -> float:
    """Ищет самую тихую точку перед панчлайном и добивает паузу до total секунд."""
    x, sr = sf.read(path)
    h = int(0.01 * sr)
    lo, hi = max(0.0, start - 0.5), min(len(x) / sr, start + 0.15)
    idx = range(int(lo * sr), int(hi * sr) - h, h)
    e = np.array([10 * np.log10((x[i:i + h] ** 2).mean() + 1e-12) for i in idx])
    cut = lo + int(np.argmin(e)) * 0.01
    existing = (e < -40).sum() * 0.01
    add = max(0.0, total - existing)
    c = int(cut * sr)
    fade = int(0.02 * sr)
    a, b = x[:c].copy(), x[c:].copy()
    a[-fade:] *= np.linspace(1, 0, fade)
    b[:fade] *= np.linspace(0, 1, fade)
    sf.write(out, np.concatenate([a, np.zeros(int(add * sr)), b]), sr, subtype="PCM_16")
    return add


def pad_tail(path: str, tail: float = 0.6) -> None:
    """Модель обрывает речь впритык (~0.15 с тишины), плеер съедает конец слова.
    Мягко гасим последние 40 мс и добавляем тишину в конец."""
    x, sr = sf.read(path)
    fade = int(0.04 * sr)
    x[-fade:] *= np.linspace(1, 0, fade)
    sf.write(path, np.concatenate([x, np.zeros(int(tail * sr))]), sr, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("-o", "--name", help="имя файла без .wav")
    ap.add_argument("-p", "--profile", default="копелян")
    ap.add_argument("-s", "--seeds", default="7,42,21")
    ap.add_argument("--pause", type=float, default=0.8, help="пауза перед панчлайном, с (0 = не трогать)")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--no-stress", action="store_true", help="не расставлять ударения автоматически")
    args = ap.parse_args()

    profile_id = PROFILES.get(args.profile.lower(), args.profile)
    raw = args.text if args.no_stress else auto_stress(args.text)
    raw = clean_text(raw)
    print("текст:", raw)
    mark_idx = len(words(raw.split(MARK)[0])) if MARK in raw else None
    text = re.sub(r"\s*\|\s*", " ", raw).strip()
    expected = words(text)
    name = args.name or "_".join(expected[:3])
    os.makedirs(OUT_DIR, exist_ok=True)

    from parakeet_mlx import from_pretrained
    asr = from_pretrained("mlx-community/parakeet-tdt-0.6b-v3")

    tmp = tempfile.mkdtemp(prefix="anekdot-")
    best = None
    for seed in [int(s) for s in args.seeds.split(",")]:
        path = os.path.join(tmp, f"seed{seed}.wav")
        generate(text, profile_id, seed, path)
        r = asr.transcribe(path)
        sc, bad = score(expected, words(r.text))
        print(f"seed {seed:>3}: score {sc:.3f}  искажений {bad}  | {r.text}")
        if best is None or sc > best[0]:
            best = (sc, seed, path, r)

    sc, seed, path, r = best
    out = os.path.join(OUT_DIR, f"{name}.wav")
    if args.pause > 0 and (mark_idx is not None or len(r.sentences) > 1):
        start, label = pause_point(r, expected, mark_idx)
        added = insert_pause(path, start, args.pause, out)
        print(f"лучший seed {seed}; пауза перед «{label}» +{added:.2f} с")
    else:
        os.replace(path, out)
        print(f"лучший seed {seed}; без вставки паузы")
    pad_tail(out)
    print(out)
    if not args.no_open:
        subprocess.run(["open", out])


if __name__ == "__main__":
    sys.exit(main())
