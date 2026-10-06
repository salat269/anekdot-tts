#!/usr/bin/env python3
"""Автоматическая расстановка ударений для TTS (RUAccent, офлайн).

Читает текст из stdin, пишет текст со знаком ударения U+0301 в stdout.
Работает в своём venv (.venv, Python 3.12): RUAccent не уживается с venv VoiceStudio.

Приоритет: ручное ударение в тексте > словарь stress.txt > RUAccent.
Ручное ударение: знак U+0301 (кирпичи́) или заглавная гласная внутри слова (кирпичИ).
Правила для OmniVoice: над «е» знак не ставим (читается как «э»),
в односложных словах и словах с «ё» знак не нужен.
"""
import os
import re
import sys
import unicodedata

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # модели лежат в models/, сеть не нужна

HERE = os.path.dirname(os.path.abspath(__file__))
ACCENT = "́"
VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
WORD = re.compile(r"[А-Яа-яЁё́+-]+")


def caps_to_accent(word: str) -> str:
    """кирпичИ / БахмУтом -> кирпичи́ / Бахму́том. Слова целиком капсом не трогаем."""
    body = word[1:]
    ups = [i for i, c in enumerate(body, 1) if c in VOWELS and c.isupper()]
    lows = [c for c in body if c.isalpha() and c.islower()]
    if len(ups) != 1 or not lows:
        return word
    i = ups[0]
    return word[:i] + word[i].lower() + ACCENT + word[i + 1:].lower()


def plus_to_accent(word: str) -> str:
    """Формат RUAccent «к+ачки» -> знак U+0301 по нашим правилам."""
    if "+" not in word:
        return word
    plain = word.replace("+", "")
    n_vowels = sum(c in VOWELS for c in plain)
    i = word.index("+")
    vowel = word[i + 1] if i + 1 < len(word) else ""
    if n_vowels < 2 or "ё" in plain.lower() or vowel.lower() == "е":
        return plain
    return word[:i] + vowel + ACCENT + word[i + 2:]


def load_dict(path: str) -> dict[str, str]:
    """stress.txt: по слову на строку, ударная гласная заглавной (качкИ) или со знаком."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        w = line.split("#")[0].strip()
        if not w:
            continue
        w = unicodedata.normalize("NFC", caps_to_accent(w))
        key = unicodedata.normalize("NFD", w).replace(ACCENT, "").lower()
        out[unicodedata.normalize("NFC", key)] = w.lower()
    return out


def main() -> None:
    text = unicodedata.normalize("NFC", sys.stdin.read())
    user = load_dict(os.path.join(HERE, "stress.txt"))

    # 1. Ручные ударения: запоминаем по позиции слова, в модель отдаём чистый текст.
    manual = {}
    plain_parts = []
    for k, m in enumerate(WORD.finditer(text)):
        w = caps_to_accent(m.group())
        if ACCENT in unicodedata.normalize("NFD", w):
            manual[k] = unicodedata.normalize("NFC", w)
    plain = WORD.sub(lambda m: unicodedata.normalize("NFD", m.group()).replace(ACCENT, ""), text)
    plain = unicodedata.normalize("NFC", plain)

    from ruaccent import RUAccent
    acc = RUAccent()
    acc.load(omograph_model_size="turbo2", use_dictionary=True, workdir=os.path.join(HERE, "models"))
    marked = acc.process_all(plain)

    # 2. RUAccent только вставляет «+», порядок слов тот же: идём параллельно.
    src_words = [m.group() for m in WORD.finditer(plain)]
    out_words = [m.group() for m in WORD.finditer(marked)]
    if len(src_words) != len(out_words):
        print(plain, end="")  # что-то пошло не так: не рискуем, отдаём без ударений
        print("stress: рассинхрон слов, ударения не расставлены", file=sys.stderr)
        return
    result = []
    for k, (src, got) in enumerate(zip(src_words, out_words)):
        if k in manual:
            w = manual[k]
        elif src.lower() in user:
            d = user[src.lower()]
            w = d[0].upper() + d[1:] if src[0].isupper() else d
        else:
            w = plus_to_accent(got)
        # регистр исходного слова (RUAccent иногда меняет первую букву)
        if src[:1].isupper():
            w = w[:1].upper() + w[1:]
        result.append(unicodedata.normalize("NFC", w))

    it = iter(result)
    print(WORD.sub(lambda m: next(it), plain), end="")


if __name__ == "__main__":
    main()
