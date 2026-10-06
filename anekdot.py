#!/usr/bin/env python3
"""Озвучка анекдота клонированным голосом через локальный VoiceStudio.

Шаги: ударения (stress.py) -> несколько дублей с разными seed -> распознавание
каждого дубля (Parakeet) -> выбор лучшего -> пауза перед панчлайном -> тишина в конце.

Знак | в тексте ставит паузу в этом месте, без него пауза идёт перед последним
предложением. Подробности в README.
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
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from parakeet_mlx import from_pretrained

from constants import (
    ACCENT, API, ASR_MODEL, DEFAULT_PAUSE, DEFAULT_PROFILE, DEFAULT_SEEDS, GEN_TIMEOUT, MARK,
    OUT_DIR, PAUSE_SEARCH_AFTER, PAUSE_SEARCH_BEFORE, PENALTY_BAD_WORD, PENALTY_TAIL_CHAR,
    PROFILES, QUIET_DB, SPLICE_FADE, TAIL_FADE, TAIL_SILENCE, WATCH_BAD,
)

# Папка скрипта. realpath, потому что запускаемся через симлинк из ~/.local/bin.
HERE = os.path.dirname(os.path.realpath(__file__))


# ---------- текст ----------

@dataclass
class Prepared:
    shown: str  # текст с ударениями и меткой |, печатаем для контроля
    text: str  # что уходит в модель
    expected: list[str]  # нормализованные слова, с ними сравниваем распознанное
    mark_idx: int | None  # номер слова, перед которым стоит метка |, или None


def auto_stress(text: str) -> str:
    """Ударения через RUAccent. stress.py работает в своём .venv, поэтому отдельным процессом."""
    r = subprocess.run(
        [os.path.join(HERE, ".venv/bin/python"), os.path.join(HERE, "stress.py")],
        input=text, capture_output=True, text=True,
    )
    if r.returncode != 0 or not r.stdout.strip():
        print("ударения: RUAccent не отработал, иду без них", file=sys.stderr)
        return text
    return r.stdout


def strip_e_accent(text: str) -> str:
    """Убирает знак ударения над е: OmniVoice читает такую е как твёрдую «э»."""
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"([еЕ])" + ACCENT, r"\1", text)
    return unicodedata.normalize("NFC", text)


def words(s: str) -> list[str]:
    """Нормализует текст для сравнения с распознанным: без ударений,
    нижний регистр, ё -> е, только слова без пунктуации."""
    s = unicodedata.normalize("NFD", s).replace(ACCENT, "")
    s = unicodedata.normalize("NFC", s).lower().replace("ё", "е")
    return re.findall(r"\w+", s)


def prepare_text(raw: str, stress: bool) -> Prepared:
    """Ударения, чистка, поиск метки паузы. Метку из текста для модели убираем."""
    if stress:
        raw = auto_stress(raw)
    raw = strip_e_accent(raw)
    mark_idx = len(words(raw.split(MARK)[0])) if MARK in raw else None
    text = re.sub(r"\s*" + re.escape(MARK) + r"\s*", " ", raw).strip()
    return Prepared(raw, text, words(text), mark_idx)


# ---------- генерация и выбор дубля ----------

def generate(text: str, profile_id: str, seed: int, path: str) -> None:
    """POST /generate в локальный VoiceStudio, ответ (wav) пишем в path.

    multipart собираем руками: в venv VoiceStudio нет requests,
    а ставить пакеты в окружение приложения не хотим.
    """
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
    with urllib.request.urlopen(req, timeout=GEN_TIMEOUT) as r, open(path, "wb") as f:
        f.write(r.read())


def score(expected: list[str], heard: list[str]) -> tuple[float, int]:
    """Насколько распознанный дубль совпадает с текстом, от 0 до 1 (больше лучше).

    * Сравниваем по буквам, склеив слова без пробелов: «Штирлицы Мюллер»
      вместо «Штирлиц и Мюллер» почти не штрафуется, это та же речь.
    * Минус PENALTY_BAD_WORD за каждое слово из WATCH_BAD («Штирлец» и т.п.).
    * Минус PENALTY_TAIL_CHAR за каждую лишнюю букву после конца текста:
      модель иногда дописывает мусор вроде «...расходилась по».
    Возвращает (оценка, число исковерканных слов).
    """
    exp, got = "".join(expected), "".join(heard)
    sm = difflib.SequenceMatcher(None, exp, got, autojunk=False)
    tail = sum(j2 - j1 for tag, i1, _, j1, j2 in sm.get_opcodes()
               if tag == "insert" and i1 == len(exp))
    bad = sum(w in WATCH_BAD for w in heard)
    return sm.ratio() - PENALTY_BAD_WORD * bad - PENALTY_TAIL_CHAR * tail, bad


@dataclass
class Take:
    seed: int
    path: str
    score: float
    asr: object  # результат parakeet: текст, предложения и токены с таймингами


def pick_best_take(prep: Prepared, profile_id: str, seeds: list[int], tmp: str) -> Take:
    """Генерирует дубль на каждый seed, распознаёт и возвращает лучший по score()."""
    asr = from_pretrained(ASR_MODEL)
    best = None
    for seed in seeds:
        path = os.path.join(tmp, f"seed{seed}.wav")
        generate(prep.text, profile_id, seed, path)
        r = asr.transcribe(path)
        sc, bad = score(prep.expected, words(r.text))
        print(f"seed {seed:>3}: score {sc:.3f}  искажений {bad}  | {r.text}")
        if best is None or sc > best.score:
            best = Take(seed, path, sc, r)
    return best


# ---------- где ставить паузу ----------

def word_starts(asr_result) -> list[tuple[str, float]]:
    """Parakeet отдаёт куски слов (токены) со временем начала. Склеиваем их в слова:
    токен с пробелом в начале открывает новое слово. Возвращает [(слово, старт_с)]."""
    out = []
    for s in asr_result.sentences:
        for t in s.tokens:
            if t.text.startswith(" ") or not out:
                out.append([t.text, t.start])
            else:
                out[-1][0] += t.text
    return [(w, t) for p, t in out for w in words(p)[:1]]


def pause_point(asr_result, expected: list[str], mark_idx: int | None) -> tuple[float, str]:
    """Момент (с), перед которым нужна пауза, и начало фразы для лога.

    Без метки: начало последнего предложения. С меткой: находим в распознанном
    тексте слово, стоявшее после |, сопоставив слова текста и распознанные слова.
    """
    last = asr_result.sentences[-1]
    if mark_idx is None:
        return last.start, last.text.strip()
    heard = word_starts(asr_result)
    blocks = difflib.SequenceMatcher(None, expected, [w for w, _ in heard], autojunk=False).get_matching_blocks()
    for a, b, n in blocks:
        if a <= mark_idx < a + n:  # слово после метки распознано
            j = b + (mark_idx - a)
            return heard[j][1], " ".join(w for w, _ in heard[j:j + 4])
    # Слово после метки распознано криво («Штирлец»): берём первое услышанное слово
    # сразу за последним совпавшим до метки. Раньше брали следующее совпавшее
    # после метки, и пауза съезжала на слово дальше («…| Штирлиц покраснел» -> перед «покраснел»).
    before = [(a, b, n) for a, b, n in blocks if n and a + n <= mark_idx]
    j = before[-1][1] + before[-1][2] if before else 0
    if j < len(heard):
        return heard[j][1], " ".join(w for w, _ in heard[j:j + 4])
    return last.start, last.text.strip()


# ---------- монтаж ----------

def frame_db(x: np.ndarray, sr: int, lo: float, hi: float, step: float = 0.01) -> np.ndarray:
    """Громкость (дБ) окнами по step секунд на отрезке [lo, hi)."""
    h = int(step * sr)
    idx = range(int(lo * sr), int(hi * sr) - h, h)
    return np.array([10 * np.log10((x[i:i + h] ** 2).mean() + 1e-12) for i in idx])


def find_quiet_point(x: np.ndarray, sr: int, start: float) -> tuple[float, float]:
    """Самая тихая точка около начала панчлайна (там режем) и сколько тишины там уже есть."""
    lo = max(0.0, start - PAUSE_SEARCH_BEFORE)
    hi = min(len(x) / sr, start + PAUSE_SEARCH_AFTER)
    db = frame_db(x, sr, lo, hi)
    return lo + int(np.argmin(db)) * 0.01, (db < QUIET_DB).sum() * 0.01


def splice_silence(x: np.ndarray, sr: int, at: float, seconds: float) -> np.ndarray:
    """Вставляет тишину в точку at, с короткими фейдами по краям склейки (без щелчка)."""
    c, fade = int(at * sr), int(SPLICE_FADE * sr)
    a, b = x[:c].copy(), x[c:].copy()
    a[-fade:] *= np.linspace(1, 0, fade)
    b[:fade] *= np.linspace(0, 1, fade)
    return np.concatenate([a, np.zeros(int(seconds * sr)), b])


def add_tail(x: np.ndarray, sr: int) -> np.ndarray:
    """Модель обрывает речь впритык (~0.15 с тишины), плеер съедает конец слова.
    Мягко гасим конец и добавляем тишину."""
    x = x.copy()
    fade = int(TAIL_FADE * sr)
    x[-fade:] *= np.linspace(1, 0, fade)
    return np.concatenate([x, np.zeros(int(TAIL_SILENCE * sr))])


def finalize(take: Take, prep: Prepared, pause: float, out: str) -> None:
    """Пауза перед панчлайном (если есть куда) + тишина в конце, запись в out."""
    x, sr = sf.read(take.path)
    if pause > 0 and (prep.mark_idx is not None or len(take.asr.sentences) > 1):
        start, label = pause_point(take.asr, prep.expected, prep.mark_idx)
        cut, existing = find_quiet_point(x, sr, start)
        added = max(0.0, pause - existing)
        x = splice_silence(x, sr, cut, added)
        print(f"лучший seed {take.seed}; пауза перед «{label}» +{added:.2f} с")
    else:
        print(f"лучший seed {take.seed}; без вставки паузы")
    sf.write(out, add_tail(x, sr), sr, subtype="PCM_16")


# ---------- main ----------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", help="текст анекдота, | отмечает место паузы")
    ap.add_argument("-o", "--name", help="имя файла без .wav (по умолчанию первые три слова)")
    ap.add_argument("-p", "--profile", default=DEFAULT_PROFILE,
                    help=f"голос: {', '.join(PROFILES)} или ID профиля VoiceStudio")
    ap.add_argument("-s", "--seeds", default=DEFAULT_SEEDS, help="seed через запятую, по дублю на каждый")
    ap.add_argument("--pause", type=float, default=DEFAULT_PAUSE, help="пауза перед панчлайном, с (0 = не трогать)")
    ap.add_argument("--out-dir", default=OUT_DIR, help="куда сохранять (или env ANEKDOT_OUT_DIR)")
    ap.add_argument("--no-stress", action="store_true", help="не расставлять ударения автоматически")
    ap.add_argument("--no-open", action="store_true", help="не открывать файл после генерации")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    prep = prepare_text(args.text, stress=not args.no_stress)
    print("текст:", prep.shown)

    profile_id = PROFILES.get(args.profile.lower(), args.profile)
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)  # папка вне репозитория, создаём при первом запуске
    out = os.path.join(args.out_dir, f"{args.name or '_'.join(prep.expected[:3])}.wav")

    with tempfile.TemporaryDirectory(prefix="anekdot-") as tmp:  # дубли удаляются после выбора
        take = pick_best_take(prep, profile_id, seeds, tmp)
        finalize(take, prep, args.pause, out)

    print(out)
    if not args.no_open:
        subprocess.run(["open", out])


if __name__ == "__main__":
    sys.exit(main())
