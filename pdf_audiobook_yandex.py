#!/usr/bin/env python3
"""
PDF → текст по главам → озвучка Yandex SpeechKit → MP3 по главам + один общий файл.

Куда вставить ключи (рабочий файл):
  Файл `.env` в этой же папке — YANDEX_API_KEY и YANDEX_FOLDER_ID.
  Другой путь: `--env-file путь` или переменные окружения в shell.
  (Если `.env` нет, скрипт подхватит `config.example.env` — это только запасной вариант.)

Нужны: ffmpeg в PATH (pydub склеивает MP3 через ffmpeg).

Голос lera и сдвиг высоты (--pitch-shift) идут через SpeechKit API v3; для alena/ermil без сдвига используется v1.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from pypdf import PdfReader

try:
    from pydub import AudioSegment
except ImportError:
    AudioSegment = None  # type: ignore[misc, assignment]

TTS_URL = "https://tts.api.cloud.yandex.net/speech/v1/tts:synthesize"
TTS_V3_URL = "https://tts.api.cloud.yandex.net/tts/v3/utteranceSynthesis"
# Лимит текста на запрос зависит от тарифа/режима; режем консервативно.
MAX_CHUNK_CHARS = 4500

# Голоса только v3 (см. документацию SpeechKit). Остальные можно через v1.
VOICES_V3_ONLY = frozenset(
    {
        "lera",
        "dasha",
        "julia",
        "masha",
        "alexander",
        "kirill",
        "anton",
        "saule_ru",
        "zamira_ru",
        "zhanar_ru",
        "yulduz_ru",
        "zamira",
        "yulduz",
    }
)

# Только одна строка (без \n внутри): иначе в класс попадал \s и «съедались» абзацы.
# «Часть …» без номера части не матчим — иначе «Часть пути, истины…» из цитаты даёт ложную границу.
CHAPTER_LINE = re.compile(
    r"^\s*("
    r"(?:ГЛАВА|Глава)[ \t]+[^\n]{1,88}|"
    r"(?:ЧАСТЬ|Часть)[ \t]+(?:первая|вторая|третья)(?:[^\n]{0,80})?"
    r")\s*$",
    re.IGNORECASE | re.MULTILINE | re.UNICODE,
)

# Повторяющиеся строки в колонтитулах этой книги (и аналогичных изданий).
RUNNING_PART_HEADERS = {
    "часть первая. старшие арканы",
    "часть вторая. младшие арканы",
    "часть третья. гадания",
}

# Те же колонтитулы без пробелов (и с точкой / без) — для strip_noise и вырезания из тела главы
RUNNING_HEADER_SQUISH = frozenset(
    {
        "частьпервая.старшиеарканы",
        "частьвторая.младшиеарканы",
        "частьтретья.гадания",
        "частьперваястаршиеарканы",
        "частьвтораямладшиеарканы",
        "частьтретьягадания",
    }
)

# Для «Глава N …»: в PDF часто две строки — короткий колонтитул и полный заголовок; оставляем самый длинный.
_GLA_ORD_PREFIXES: list[tuple[str, int]] = [
    ("тринадцат", 13),
    ("двенадцат", 12),
    ("одиннадцат", 11),
    ("тринад", 13),
    ("двенад", 12),
    ("одиннад", 11),
    ("десят", 10),
    ("девят", 9),
    ("восьм", 8),
    ("седьм", 7),
    ("шест", 6),
    ("пят", 5),
    ("четверт", 4),
    ("четв", 4),
    ("трет", 3),
    ("втор", 2),
    ("перв", 1),
]


def _gchapter_ordinal(title: str) -> int | None:
    n = _normalize_heading(title)
    if not n.startswith("глава "):
        return None
    tail = n[len("глава ") :].strip()
    words = tail.split()
    if not words:
        return None
    fragments: list[str] = [words[0]]
    # «Глава ч ЕТВЕРТАЯ», «Глава ш ЕСТАЯ» и т.п.
    if len(words[0]) <= 2 and len(words) > 1 and words[0].isalpha():
        fragments.append(words[0] + words[1])
        fragments.append(words[1])
    for w in fragments:
        for pref, num in _GLA_ORD_PREFIXES:
            if w.startswith(pref):
                return num
    return None


def _part_section_key(title: str) -> str | None:
    n = _normalize_heading(title)
    if not n.startswith("часть "):
        return None
    parts = n.split()
    if len(parts) < 2:
        return None
    w = parts[1]
    if w.startswith("перв"):
        return "p1"
    if w.startswith("втор"):
        return "p2"
    if w.startswith("трет"):
        return "p3"
    return None


def _dedupe_section_headers(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    best_g: dict[int, re.Match[str]] = {}
    best_p: dict[str, re.Match[str]] = {}
    for m in matches:
        t = m.group(1)
        o = _gchapter_ordinal(t)
        if o is not None:
            if o not in best_g or len(t) > len(best_g[o].group(1)):
                best_g[o] = m
            continue
        pk = _part_section_key(t)
        if pk is not None:
            if pk not in best_p or len(t) > len(best_p[pk].group(1)):
                best_p[pk] = m
    out: list[re.Match[str]] = []
    for m in matches:
        t = m.group(1)
        o = _gchapter_ordinal(t)
        if o is not None:
            if m is best_g[o]:
                out.append(m)
            continue
        pk = _part_section_key(t)
        if pk is not None:
            if m is best_p[pk]:
                out.append(m)
            continue
        out.append(m)
    out.sort(key=lambda x: x.start())
    return out

# Обрезка «справочного хвоста» (после основного текста)
TAIL_CUT = re.compile(
    r"(?ms)^\s*(?:"
    r"ПРИМЕЧАНИЯ|Примечания|"
    r"СПИСОК\s+ЛИТЕРАТУРЫ|Список\s+литературы|"
    r"ЛИТЕРАТУРА|Литература|"
    r"БИБЛИОГРАФИЯ|Библиография|"
    r"ИСТОЧНИКИ|Источники|"
    r"УКАЗАТЕЛЬ|Указатель"
    r")\b.*$"
)


def load_env(env_path: Path | None) -> None:
    base = Path(__file__).resolve().parent
    if env_path and env_path.is_file():
        load_dotenv(env_path)
    else:
        env_local = base / ".env"
        example = base / "config.example.env"
        if env_local.is_file():
            load_dotenv(env_local)
        elif example.is_file():
            load_dotenv(example)
        load_dotenv()


def extract_pdf_text(pdf_path: Path, start_page: int, end_page: int | None) -> str:
    reader = PdfReader(str(pdf_path))
    n = len(reader.pages)
    hi = n if end_page is None else min(end_page, n)
    lo = max(0, start_page)
    parts: list[str] = []
    for i in range(lo, hi):
        page = reader.pages[i]
        parts.append(page.extract_text() or "")
    return "\n\n".join(parts)


def extract_pdf_text_for_llm(
    pdf_path: Path,
    start_page: int,
    end_page: int | None,
    *,
    hyphen_fix: bool,
) -> str:
    """
    Текст из PDF с минимальной обработкой: для правки/структурирования в LLM (Qwen и т.д.).
    Без склейки абзацев, без «исправления» заглавных и без разбиения на главы.
    """
    t = extract_pdf_text(pdf_path, start_page, end_page)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = _normalize_unicode_spaces(t)
    if hyphen_fix:
        t = re.sub(r"-\n\s*([а-яёa-z])", r"\1", t)
        t = re.sub(r"-\n\s*([А-ЯЁA-Z])", r"\1", t)
    return t.rstrip() + "\n"


def _fix_spaced_single_letters(text: str) -> str:
    """
    Артефакт PDF: буквы заголовка с пробелами («Г Л А В А»).
    Склеиваем только пары «X Y», где обе — ровно одна заглавная буква подряд.
    Старый вариант съедал пробел в «ГЛАВА ПЕРВАЯ» → «ГЛАВАПЕРВАЯ» и ломал разбиение глав.
    """
    pattern = re.compile(r"(?<![А-ЯЁA-Z])([А-ЯЁA-Z])\s+([А-ЯЁA-Z])(?![А-ЯЁA-Z])")
    prev = None
    while prev != text:
        prev = text
        text = pattern.sub(r"\1\2", text)
    return text


def _normalize_unicode_spaces(s: str) -> str:
    """Неразрывные/узкие пробелы из PDF — в обычный, иначе regex’ы и strip не срабатывают."""
    for ch in (
        "\u00a0",
        "\u2007",
        "\u2009",
        "\u200a",
        "\u202f",
        "\u2060",
    ):
        s = s.replace(ch, " ")
    return s


# Сноска в полях: «52 а) б)», варианты без пробелов и с Unicode-скобками
_FOOTNOTE_LINE = re.compile(
    r"^\d{1,3}\s*[аaА]\s*[\)）]\s*[бbБ]\s*[\)）]\s*$",
    re.I,
)
_FOOTNOTE_COMPACT = re.compile(
    r"^\d{1,3}[аaА][\)）][бbБ][\)）]\s*$",
    re.I,
)

# Начало строки, после которого не склеиваем с предыдущей (заголовки, рисунки, сноски)
_STRUCTURAL_LINE_START = re.compile(
    r"^(?:ГЛАВА|ЧАСТЬ|Глава|Часть|Рис\.|Fig\.|"
    r"\d{1,3}\s*[аaА]\s*[\)）]\s*[бbБ]\s*[\)）]|"
    r"\d{1,3}[аaА][\)）][бbБ][\)）]|"
    r"ЧАСТЬПЕРВАЯ|ЧАСТЬВТОРАЯ|ЧАСТЬТРЕТЬЯ)",
    re.I,
)

# «Глава ч ЕТВЕРТАЯ» и т.п. — первая буква порядкового слова оторвана пробелом
_GLA_ORD_BROKEN = [
    (re.compile(r"(?i)глава\s+ч\s+етвертая\b"), "Глава четвертая"),
    (re.compile(r"(?i)глава\s+ш\s+естая\b"), "Глава шестая"),
    (re.compile(r"(?i)глава\s+т\s+ретья\b"), "Глава третья"),
    (re.compile(r"(?i)глава\s+в\s+торая\b"), "Глава вторая"),
    (re.compile(r"(?i)глава\s+п\s+ервая\b"), "Глава первая"),
    (re.compile(r"(?i)глава\s+п\s+ятая\b"), "Глава пятая"),
    (re.compile(r"(?i)глава\s+с\s+едьмая\b"), "Глава седьмая"),
    (re.compile(r"(?i)глава\s+в\s+осьмая\b"), "Глава восьмая"),
    (re.compile(r"(?i)глава\s+д\s+евятая\b"), "Глава девятая"),
    (re.compile(r"(?i)глава\s+о\s+диннадцатая\b"), "Глава одиннадцатая"),
    (re.compile(r"(?i)глава\s+д\s+венадцатая\b"), "Глава двенадцатая"),
    (re.compile(r"(?i)глава\s+т\s+ринадцатая\b"), "Глава тринадцатая"),
]

_HEADER_LINE_START = re.compile(r"^(?:ГЛАВА|ЧАСТЬ|Глава|Часть)\b", re.I)


def _collapse_spaced_caps_runs(s: str) -> str:
    """Подряд идущие заглавные в PDF разорваны пробелами: А Б В → АБВ."""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(?<=[А-ЯЁA-Z])\s+(?=[А-ЯЁA-Z])", "", s)
    return s


def _repair_header_subtitle_part(s: str) -> str:
    s = _collapse_spaced_caps_runs(s)
    # «МИРСКИЕКАРТ ы» → «МИРСКИЕ КАРТЫ»
    s = re.sub(r"(?i)МИРСКИЕ(?=КАРТ)", "МИРСКИЕ ", s)
    # «…КАРТ ы» в конце подзаголовка (не трогаем «ОТКР ы …» в середине)
    s = re.sub(r"([А-ЯЁA-Z]{2,})\s+([а-яё])(?=\s*\.|\s*$)", r"\1\2", s)
    return s


def _repair_chapter_heading_line(line: str) -> str:
    s = line.strip()
    if not _HEADER_LINE_START.match(s):
        return s
    parts = re.split(r"\s+\.\s+", s, maxsplit=1)
    if len(parts) == 2:
        left, right = parts[0].strip(), parts[1].strip()
        for rx, rep in _GLA_ORD_BROKEN:
            left = rx.sub(rep, left)
        left = _collapse_spaced_caps_runs(left)
        right = _repair_header_subtitle_part(right)
        s = f"{left} . {right}"
    else:
        for rx, rep in _GLA_ORD_BROKEN:
            s = rx.sub(rep, s)
        s = _collapse_spaced_caps_runs(s)
    return s


def _repair_chapter_headings_in_text(text: str) -> str:
    lines = text.split("\n")
    return "\n".join(_repair_chapter_heading_line(ln) if ln.strip() else ln for ln in lines)


def _split_glued_chapter_headings(t: str) -> str:
    """
    В PDF заголовок часто прилипает к концу абзаца без перевода строки; после склейки строк
    «ГЛАВА …» не матчится как отдельная строка. Отделяем заголовок переводом строки.
    """
    # После конца предложения
    t = re.sub(
        r"([.!?…»\"])\s+((?:ГЛАВА|ЧАСТЬ|Глава|Часть)\s+)",
        r"\1\n\2",
        t,
    )
    # После строчной буквы (рус/lat) — типичная склейка «…текста ГЛАВА ПЕРВАЯ»
    t = re.sub(
        r"(?<=[а-яёa-z])\s+((?:ГЛАВА|ЧАСТЬ|Глава|Часть)\s+)",
        r"\n\1",
        t,
    )
    return t


def normalize_for_tts(raw: str, join_spaced_caps: bool) -> str:
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    t = _normalize_unicode_spaces(t)
    t = _split_glued_chapter_headings(t)
    # Переносы через дефис в конце строки
    t = re.sub(r"-\n\s*([а-яёa-z])", r"\1", t)
    t = re.sub(r"-\n\s*([А-ЯЁA-Z])", r"\1", t)
    lines = [_normalize_unicode_spaces(ln).strip() for ln in t.split("\n")]
    merged: list[str] = []
    buf = ""
    sentence_end = frozenset(".!?…»\"")
    for line in lines:
        if not line:
            if buf:
                merged.append(buf)
                buf = ""
            merged.append("")
            continue
        if buf:
            tail = buf.rstrip()
            ends_sentence = bool(tail) and tail[-1] in sentence_end
            if ends_sentence or _STRUCTURAL_LINE_START.match(line):
                merged.append(buf)
                buf = line
            else:
                # Перенос строки в PDF (в т.ч. перед именём с заглавной: «чем» / «Уэйт»)
                buf = f"{buf} {line}"
        else:
            buf = line
    if buf:
        merged.append(buf)
    t = "\n".join(merged)
    t = re.sub(r"[ \t]+", " ", t)
    if join_spaced_caps:
        t = _fix_spaced_single_letters(t)
    t = _repair_chapter_headings_in_text(t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def strip_noise_lines(text: str) -> str:
    out: list[str] = []
    for ln in text.split("\n"):
        s = _normalize_unicode_spaces(ln).strip()
        if not s:
            out.append("")
            continue
        if re.fullmatch(r"\d{1,4}", s):
            continue
        if re.fullmatch(r"П\d+", s, flags=re.I):
            continue
        if re.search(r"ISBN|ISB\s*N", s, flags=re.I):
            continue
        # Сноски/подписи к рисункам в полях: «52 а) б)», в т.ч. без пробелов / Unicode-скобки
        if _FOOTNOTE_LINE.match(s) or _FOOTNOTE_COMPACT.match(s):
            continue
        # «Рис. 5», «Рис.12», редко другая точка (Unicode)
        if re.fullmatch(r"Рис\s*[\.\uFF0E\u00B7]\s*\d+[a-zа-яё]?\s*", s, flags=re.I):
            continue
        if re.fullmatch(r"Рис\s*[\.\uFF0E\u00B7]\s*\d+.*", s, flags=re.I) and len(s) < 120:
            continue
        # Колонтитул без пробелов между словами (артефакт PDF)
        squish = re.sub(r"\s+", "", s).casefold()
        if squish in RUNNING_HEADER_SQUISH:
            continue
        # Сноска, прилипшая к строке заголовка в PDF: «…КАРТ ы 61 а) б)»
        if re.match(r"^(?:ГЛАВА|ЧАСТЬ|Глава|Часть)\b", s, re.I):
            s = re.sub(r"\s+\d{1,3}\s*[аaА]\)\s*[бbБ]\)\s*$", "", s, flags=re.I)
        out.append(s)
    return "\n".join(out)


def cut_reference_tail(text: str, no_cut: bool) -> str:
    if no_cut:
        return text
    m = TAIL_CUT.search(text)
    if m:
        return text[: m.start()].rstrip()
    return text


def _normalize_heading(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).casefold()


def _spurious_chapter_heading(title: str) -> bool:
    """Случайно склеенный с абзацем заголовок части (типичный артефакт PDF)."""
    t = _normalize_heading(title)
    if not t.startswith(("глава ", "часть ")):
        return True
    junk = (" я ", " для ", "таролог", "клиента", "порекомендовала", "рекомендовала")
    return t.startswith("часть ") and any(x in t for x in junk)


def _merge_consecutive_same_titles(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    """Одинаковые заголовки подряд (колонтитулы) — одна граница главы."""
    out: list[re.Match[str]] = []
    for m in matches:
        t = _normalize_heading(m.group(1))
        if out and t == _normalize_heading(out[-1].group(1)):
            continue
        out.append(m)
    return out


def _is_page_running_header_line(line: str) -> bool:
    """
    Отдельная строка — колонтитул «Глава …» / «Часть …» (повтор на каждой странице PDF).
    Не трогает обычный текст, где эти слова в середине абзаца.
    """
    s = _normalize_unicode_spaces(line).strip()
    if not s:
        return False
    if CHAPTER_LINE.fullmatch(s):
        return True
    squish = re.sub(r"\s+", "", s).casefold()
    if squish in RUNNING_HEADER_SQUISH:
        return True
    return False


def strip_running_headers_from_chapter_body(body: str, chapter_title: str) -> str:
    """
    Убирает из тела главы повторяющиеся строки-заголовки, оставшиеся в тексте после дедупа границ.
    Вступление (00_…) не режем — там может быть оглавление со строками «Глава …».
    """
    if chapter_title.startswith("00_"):
        return body
    lines = body.split("\n")
    if not lines:
        return body
    out: list[str] = [lines[0]]
    for ln in lines[1:]:
        if _is_page_running_header_line(ln):
            continue
        out.append(ln)
    return "\n".join(out)


def _filter_chapter_matches(
    matches: list[re.Match[str]],
    *,
    include_parts: bool,
) -> list[re.Match[str]]:
    out: list[re.Match[str]] = []
    for m in matches:
        title = m.group(1).strip()
        norm = _normalize_heading(title)
        if not include_parts and (
            norm in RUNNING_PART_HEADERS or _part_section_key(title) is not None
        ):
            continue
        out.append(m)
    return out


def split_chapters(text: str, keep_preamble: bool, *, include_parts: bool) -> list[tuple[str, str]]:
    """
    Возвращает список (заголовок_главы, тело).
    """
    raw_matches = [m for m in CHAPTER_LINE.finditer(text) if not _spurious_chapter_heading(m.group(1))]
    raw_matches = _merge_consecutive_same_titles(raw_matches)
    matches = _filter_chapter_matches(raw_matches, include_parts=include_parts)
    matches = _dedupe_section_headers(matches)
    if not matches:
        return [("Глава_01_весь_текст", text.strip())]

    chapters: list[tuple[str, str]] = []
    if keep_preamble and matches[0].start() > 0:
        pre = text[: matches[0].start()].strip()
        if pre:
            chapters.append(("00_вступление", pre))

    for i, m in enumerate(matches):
        title = re.sub(r"\s+", " ", m.group(1).strip())
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        body = strip_running_headers_from_chapter_body(body, title)
        chapters.append((title, body))
    return chapters


def slug_title(title: str, index: int) -> str:
    title = _repair_chapter_heading_line(title)
    safe = re.sub(r'[<>:"/\\|?*]', "", title)
    safe = safe.replace("\n", " ").strip()
    if len(safe) > 80:
        safe = safe[:80].rstrip() + "…"
    prefix = f"{index:02d}_"
    return prefix + safe


def chunk_text(text: str, max_len: int) -> list[str]:
    text = text.strip()
    if len(text) <= max_len:
        return [text]
    parts: list[str] = []
    buf = ""
    for para in re.split(r"\n\s*\n", text):
        p = para.strip()
        if not p:
            continue
        candidate = (buf + "\n\n" + p).strip() if buf else p
        if len(candidate) <= max_len:
            buf = candidate
            continue
        if buf:
            parts.append(buf)
            buf = ""
        if len(p) <= max_len:
            buf = p
            continue
        start = 0
        while start < len(p):
            end = min(start + max_len, len(p))
            if end < len(p):
                cut = p.rfind(". ", start, end)
                if cut == -1 or cut < start + max_len // 2:
                    cut = p.rfind(" ", start, end)
                if cut > start:
                    end = cut + 1
            parts.append(p[start:end].strip())
            start = end
    if buf:
        parts.append(buf)
    return [x for x in parts if x]


def _auth_headers(api_key: str | None, iam_token: str | None) -> dict[str, str]:
    if not api_key and not iam_token:
        raise SystemExit("Нужен YANDEX_API_KEY или YANDEX_IAM_TOKEN в .env / окружении.")
    if api_key:
        return {"Authorization": f"Api-Key {api_key}"}
    return {"Authorization": f"Bearer {iam_token}"}


def _tts_use_v3(voice: str, pitch_shift: float | None) -> bool:
    v = voice.casefold()
    if v in {x.casefold() for x in VOICES_V3_ONLY}:
        return True
    return pitch_shift is not None and abs(float(pitch_shift)) > 1e-6


def _v3_extract_b64(obj: object) -> str | None:
    if not isinstance(obj, dict):
        return None
    ac = obj.get("audioChunk") or obj.get("audio_chunk")
    if isinstance(ac, dict):
        d = ac.get("data")
        if isinstance(d, str) and d:
            return d
    if "result" in obj:
        return _v3_extract_b64(obj["result"])
    return None


def _collect_v3_audio_body(resp: requests.Response) -> bytes:
    out = bytearray()
    # Поток строк JSON (типично для unary→stream в gRPC-gateway)
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        b64 = _v3_extract_b64(obj)
        if b64:
            out.extend(base64.b64decode(b64))
    if out:
        return bytes(out)
    # Один JSON в теле
    try:
        obj = resp.json()
    except json.JSONDecodeError:
        return b""
    b64 = _v3_extract_b64(obj)
    if b64:
        return base64.b64decode(b64)
    return b""


def yandex_synthesize_chunk_v1(
    text: str,
    *,
    api_key: str | None,
    iam_token: str | None,
    folder_id: str,
    voice: str,
    lang: str,
    emotion: str | None,
    speed: float | None,
) -> bytes:
    headers = _auth_headers(api_key, iam_token)
    data: dict[str, str | float] = {
        "text": text,
        "lang": lang,
        "voice": voice,
        "format": "mp3",
        "folderId": folder_id,
    }
    if emotion:
        data["emotion"] = emotion
    if speed is not None:
        data["speed"] = speed
    r = requests.post(TTS_URL, headers=headers, data=data, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"TTS v1 HTTP {r.status_code}: {r.text[:500]}")
    return r.content


def yandex_synthesize_chunk_v3(
    text: str,
    *,
    api_key: str | None,
    iam_token: str | None,
    folder_id: str,
    voice: str,
    emotion: str | None,
    speed: float | None,
    pitch_shift: float | None,
) -> bytes:
    headers = _auth_headers(api_key, iam_token)
    headers["Content-Type"] = "application/json"
    if folder_id:
        headers["x-folder-id"] = folder_id

    hints: list[dict[str, str | float]] = [{"voice": voice}]
    if emotion:
        hints.append({"role": emotion})
    if speed is not None:
        hints.append({"speed": float(speed)})
    if pitch_shift is not None and abs(float(pitch_shift)) > 1e-6:
        hints.append({"pitchShift": float(pitch_shift)})

    payload: dict[str, object] = {
        "text": text,
        "hints": hints,
        "unsafeMode": True,
        "outputAudioSpec": {
            "containerAudio": {"containerAudioType": "MP3"},
        },
    }
    r = requests.post(TTS_V3_URL, headers=headers, json=payload, timeout=180, stream=True)
    if r.status_code != 200:
        raise RuntimeError(f"TTS v3 HTTP {r.status_code}: {r.text[:500]}")
    audio = _collect_v3_audio_body(r)
    if not audio:
        raise RuntimeError(
            "TTS v3: пустой ответ (нет audioChunk). Проверьте голос и роль ai.speechkit-tts.user."
        )
    return audio


def yandex_synthesize_chunk(
    text: str,
    *,
    api_key: str | None,
    iam_token: str | None,
    folder_id: str,
    voice: str,
    lang: str,
    emotion: str | None,
    speed: float | None,
    pitch_shift: float | None,
) -> bytes:
    if _tts_use_v3(voice, pitch_shift):
        return yandex_synthesize_chunk_v3(
            text,
            api_key=api_key,
            iam_token=iam_token,
            folder_id=folder_id,
            voice=voice,
            emotion=emotion,
            speed=speed,
            pitch_shift=pitch_shift,
        )
    return yandex_synthesize_chunk_v1(
        text,
        api_key=api_key,
        iam_token=iam_token,
        folder_id=folder_id,
        voice=voice,
        lang=lang,
        emotion=emotion,
        speed=speed,
    )


def synthesize_long_text(
    text: str,
    *,
    api_key: str | None,
    iam_token: str | None,
    folder_id: str,
    voice: str,
    lang: str,
    emotion: str | None,
    speed: float | None,
    pitch_shift: float | None,
    pause_ms: int,
) -> AudioSegment:
    if AudioSegment is None:
        raise SystemExit("Установите pydub и ffmpeg для склейки аудио.")
    chunks = chunk_text(text, MAX_CHUNK_CHARS)
    combined = AudioSegment.silent(duration=0)
    for i, ch in enumerate(chunks):
        raw = yandex_synthesize_chunk(
            ch,
            api_key=api_key,
            iam_token=iam_token,
            folder_id=folder_id,
            voice=voice,
            lang=lang,
            emotion=emotion,
            speed=speed,
            pitch_shift=pitch_shift,
        )
        seg = AudioSegment.from_mp3(io.BytesIO(raw))
        combined += seg
        if i < len(chunks) - 1 and pause_ms > 0:
            combined += AudioSegment.silent(duration=pause_ms)
        time.sleep(0.15)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF → главы → Yandex TTS → MP3")
    parser.add_argument("--pdf", type=Path, required=True, help="Путь к PDF")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output_audio"),
        help="Папка для MP3 и промежуточного текста",
    )
    parser.add_argument("--env-file", type=Path, default=None, help="Путь к .env")
    parser.add_argument("--start-page", type=int, default=0, help="0-based первая страница")
    parser.add_argument("--end-page", type=int, default=None, help="0-based последняя (не включая)")
    parser.add_argument(
        "--keep-preamble",
        action="store_true",
        help="Сохранить текст до первой «Часть/Глава» отдельной дорожкой 00_вступление",
    )
    parser.add_argument(
        "--include-parts",
        action="store_true",
        help="Делить также по строкам «Часть первая/вторая/третья…» (один раз на часть)",
    )
    parser.add_argument(
        "--no-cut-tail",
        action="store_true",
        help="Не обрезать хвост по ключевым словам (литература, примечания, …)",
    )
    parser.add_argument(
        "--no-join-caps",
        action="store_true",
        help="Не склеивать пробелы между ЗАГЛАВНЫМИ буквами (артефакты PDF)",
    )
    parser.add_argument(
        "--voice",
        default="lera",
        help="Голос SpeechKit: lera (v3), alena, ermil, …",
    )
    parser.add_argument("--lang", default="ru-RU")
    parser.add_argument(
        "--emotion",
        default=None,
        help="v1: emotion; v3: role (neutral, friendly, good, … — см. документацию голоса)",
    )
    parser.add_argument("--speed", type=float, default=None, help="Скорость, если поддерживается API")
    parser.add_argument(
        "--pitch-shift",
        type=float,
        default=-37.0,
        help="Сдвиг высоты (Гц), только API v3, диапазон ориентировочно −1000…1000. 0 = не менять",
    )
    parser.add_argument("--pause-ms", type=int, default=350, help="Пауза между кусками текста внутри главы")
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Только извлечь и сохранить текст по главам, без запросов к API",
    )
    parser.add_argument(
        "--keep-orphan-text",
        action="store_true",
        help="Не удалять старые *.txt в text_chapters/ перед записью (иначе не останется двух 01_, 02_ от разных прогонов)",
    )
    parser.add_argument(
        "--report-heading-lines",
        action="store_true",
        help="В stderr: сколько строк вида «Глава/Часть …» найдено в тексте и список уникальных (для ручной проверки)",
    )
    parser.add_argument(
        "--dump-fulltext",
        action="store_true",
        help="Сохранить весь извлечённый текст в один UTF-8 файл (для Qwen/другой LLM), без normalize/split",
    )
    parser.add_argument(
        "--fulltext-file",
        type=Path,
        default=None,
        help="Путь для --dump-fulltext (по умолчанию: out-dir/full_text_for_llm.txt)",
    )
    parser.add_argument(
        "--fulltext-hyphen-fix",
        action="store_true",
        help="С --dump-fulltext: убрать переносы через дефис в конце строки",
    )
    parser.add_argument(
        "--merged-name",
        default="00_полная_книга.mp3",
        help="Имя объединённого файла в out-dir",
    )
    args = parser.parse_args()

    load_env(args.env_file)

    if args.dump_fulltext:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.fulltext_file or (args.out_dir / "full_text_for_llm.txt")
        blob = extract_pdf_text_for_llm(
            args.pdf,
            args.start_page,
            args.end_page,
            hyphen_fix=args.fulltext_hyphen_fix,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(blob, encoding="utf-8")
        print(
            f"Полный текст: {len(blob)} символов → {out_path.resolve()}",
            "(передайте файл в Qwen: попросите восстановить абзацы, заголовки глав и убрать колонтитулы).",
        )
        return

    api_key = os.environ.get("YANDEX_API_KEY") or None
    iam = os.environ.get("YANDEX_IAM_TOKEN") or None
    folder_id = os.environ.get("YANDEX_FOLDER_ID")
    if not args.text_only and not folder_id:
        print(
            "Укажите YANDEX_FOLDER_ID в .env (рядом со скриптом) или в переменных окружения.",
            file=sys.stderr,
        )
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = extract_pdf_text(args.pdf, args.start_page, args.end_page)
    norm = normalize_for_tts(raw, join_spaced_caps=not args.no_join_caps)
    norm = strip_noise_lines(norm)
    norm = cut_reference_tail(norm, no_cut=args.no_cut_tail)
    chapters = split_chapters(
        norm,
        keep_preamble=args.keep_preamble,
        include_parts=args.include_parts,
    )

    if args.report_heading_lines:
        raw_h = [m.group(1).strip() for m in CHAPTER_LINE.finditer(norm)]
        uniq = sorted({_normalize_heading(h) for h in raw_h})
        print(
            f"[report-heading-lines] вхождений строк-заголовков (как в PDF): {len(raw_h)}, уникальных: {len(uniq)}",
            file=sys.stderr,
        )
        for u in uniq[:80]:
            print(f"  · {u}", file=sys.stderr)
        if len(uniq) > 80:
            print(f"  … и ещё {len(uniq) - 80}", file=sys.stderr)

    text_dir = args.out_dir / "text_chapters"
    text_dir.mkdir(parents=True, exist_ok=True)

    if not args.keep_orphan_text:
        removed = 0
        for p in text_dir.glob("*.txt"):
            p.unlink()
            removed += 1
        if removed:
            print(f"Удалены старые файлы в text_chapters: {removed}", file=sys.stderr)

    for idx, (title, body) in enumerate(chapters, start=1):
        fn = slug_title(title, idx) + ".txt"
        (text_dir / fn).write_text(body, encoding="utf-8")

    if args.text_only:
        extra = (
            ""
            if args.keep_orphan_text
            else " Старые *.txt в text_chapters удалены перед записью."
        )
        print(f"Готово: {len(chapters)} фрагментов в {text_dir.resolve()}.{extra}")
        return

    if AudioSegment is None:
        print("Для озвучки нужен pydub и ffmpeg.", file=sys.stderr)
        sys.exit(1)

    merged = AudioSegment.silent(duration=0)
    chapter_gap = AudioSegment.silent(duration=1200)

    for idx, (title, body) in enumerate(chapters, start=1):
        base = slug_title(title, idx)
        mp3_name = base + ".mp3"
        out_mp3 = args.out_dir / mp3_name
        print(f"Synthesize [{idx}/{len(chapters)}]: {mp3_name} …")
        pitch = None if abs(args.pitch_shift) < 1e-6 else args.pitch_shift
        audio = synthesize_long_text(
            body,
            api_key=api_key,
            iam_token=iam,
            folder_id=folder_id or "",
            voice=args.voice,
            lang=args.lang,
            emotion=args.emotion,
            speed=args.speed,
            pitch_shift=pitch,
            pause_ms=args.pause_ms,
        )
        audio.export(str(out_mp3), format="mp3")
        merged += audio
        if idx < len(chapters):
            merged += chapter_gap

    merged_path = args.out_dir / args.merged_name
    merged.export(str(merged_path), format="mp3")
    print(f"Объединённый файл: {merged_path}")


if __name__ == "__main__":
    main()
