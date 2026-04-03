#!/usr/bin/env python3
"""
PDF → текст по главам → LLM (очистка + ударения + паузы + акценты) → edge_tts → MP3.

LLM делает всю подготовку текста: очистку артефактов PDF, расстановку ударений,
разметку пауз и смысловых акцентов. Python только парсит PDF, вызывает LLM и edge_tts.

Сэмпл (сравнение двух моделей):
  python pdf_audiobook_edge.py --pdf book.pdf --compare-sample --sample-pages 5-8

Полный запуск:
  python pdf_audiobook_edge.py --pdf book.pdf --llm-model yandexgpt-lite --keep-preamble --include-parts
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import edge_tts
import requests
from dotenv import load_dotenv

try:
    from pydub import AudioSegment
except ImportError:
    AudioSegment = None  # type: ignore[misc, assignment]

from pdf_audiobook_yandex import (
    extract_pdf_text,
    normalize_for_tts,
    strip_noise_lines,
    cut_reference_tail,
    split_chapters,
    slug_title,
    chunk_text,
    load_env,
)

# ─── Настройки ────────────────────────────────────────────────────────────────

VOICE = "ru-RU-SvetlanaNeural"
RATE = "-10%"
PITCH = "-5Hz"
VOLUME = "+0%"

PARA_PAUSE_MS = 700
CHAPTER_PAUSE_MS = 2000
TITLE_PAUSE_MS = 1200

MAX_CONCURRENT_CHAPTERS = 5

LLM_API_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
LLM_CHUNK_SIZE = 4000

LLM_SYSTEM_PROMPT = """\
Ты — профессиональный редактор-фонограф. Подготовь текст для озвучки аудиокниги о Таро.

1. ОЧИСТКА:
   а) Удали КОЛОНТИТУЛЫ — это короткие повторяющиеся строки, которые PDF вставляет \
   на каждой странице. Они НЕ являются началом новой главы. Список колонтитулов этой книги: \
   «СТАРШИЕ АРКАНЫ», «МЛАДШИЕ АРКАНЫ», «ЧАСТЬ ПЕРВАЯ. СТАРШИЕ АРКАНЫ», \
   «ЧАСТЬ ВТОРАЯ. МЛАДШИЕ АРКАНЫ», «ЧАСТЬ ТРЕТЬЯ. ГАДАНИЯ», \
   «СЕМЬДЕСЯТ ВОСЕМЬ СТУПЕНЕЙ МУДРОСТИ», «ПРЕДИСЛОВИЕ К ТРЕТЬЕМУ ИЗДАНИЮ», \
   «ВВЕДЕНИЕ», а также варианты со слипшимися словами (ЧАСТЬПЕРВАЯ. СТАРШИЕАРКАНЫ). \
   Если эти строки стоят отдельно или вклеены в начало/конец абзаца — удали их.
   б) НЕ удаляй названия глав! Названия глав начинаются со слова «Глава» \
   (например «Глава четвёртая. Мирские карты») — их ОСТАВЛЯЙ.
   в) Удали номера страниц (отдельные числа), маркеры рисунков (Рис. N), сноски (N а) б)).
   г) Исправь слипшиеся слова (ВТаро → В Таро, ВИталии → В Италии).
   д) Исправь разорванные слова (пи щевого → пищевого, Г ермес → Гермес, \
   ощу щала → ощущала, глу бокий → глубокий, Семь- десят → Семьдесят).

2. УДАРЕНИЯ (знак ◌́, U+0301 после ударной гласной):
   Ставь ударение на именах, терминах и специальных словах во ВСЕХ словоформах. \
   НЕ ставь ударения на обычных русских словах.
   Справочник ударений (применяй ко всем падежам/числам/формам):
   - Таро́, таро́кки, арка́н (арка́ны, арка́нов...), триу́мф (триу́мфы...)
   - Иерофа́нт, кадуце́й, Каббала́, каббали́ст, каббалисти́ческий
   - эзоте́рика, эзотери́ческий, окку́льтный, оккульти́ст, оккульти́зм
   - архети́п (архети́пы...), алхи́мик, андроги́н, гно́стик
   - сфи́ра (сфи́ры, сфи́р), эмана́ция
   - Уэ́йт, ра́йдеровский (ра́йдеровской...), Бе́мбо, Па́мела, Виско́нти
   - Ле́ви (Элифа́с Ле́ви), Кро́ули, Ре́йчел По́ллак
   - Жебеле́н, Бэ́тмен, Джо́кер, Ме́рлин, Арту́р
   - Э́рос, Асклепи́й, Герме́с, Плато́н, Фре́йд, Ю́нг
   - Ме́лвилл, Э́лиот, Га́млет, Мо́би Дик

3. ПАУЗЫ:
   - [ПАУЗА:700мс] — между абзацами, после важных мыслей
   - [ПАУЗА:1200мс] — после заголовков глав/разделов
   - [ПАУЗА:400мс] — внутри длинных предложений для дыхания диктора
   НЕ ставь паузу в самом начале и в самом конце текста. НЕ ставь две паузы подряд.

4. ВЫРАЗИТЕЛЬНОСТЬ: [АКЦЕНТ]слово[/АКЦЕНТ] — ключевые слова, которые диктор выделил бы \
голосом. 2-3 на абзац максимум. Не злоупотребляй.

5. НЕ меняй содержание, стиль и смысл. НЕ добавляй от себя. НЕ сокращай. \
НЕ пропускай части текста. Верни ВЕСЬ текст целиком.

Верни ТОЛЬКО подготовленный текст.\
"""



# ─── Словарь точечных исправлений ударений (для слов где LLM стабильно ошибается) ─

def load_stress_fixes() -> dict[str, str]:
    p = Path(__file__).resolve().parent / "stress_dict.json"
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def apply_stress_fixes(text: str, fixes: dict[str, str]) -> str:
    """Точечная замена слов где LLM стабильно ставит неверное ударение."""
    for word, replacement in fixes.items():
        # Убираем возможный неправильный U+0301 из слова перед заменой
        pattern_chars = [re.escape(c) + '\u0301?' for c in word]
        pattern = re.compile(r'(?<![а-яёА-ЯЁ])' + ''.join(pattern_chars) + r'(?![а-яёА-ЯЁ\u0301])')
        text = pattern.sub(replacement, text)
    return text


# ─── Модели, требующие OpenAI-совместимый API (open-source на Yandex) ─────────

OPENAI_API_MODELS = frozenset({
    "qwen3.5-35b-a3b-fp8",
    "qwen3-235b-a22b-fp8",
    "qwen3-235b-a22b-instruct-2507-fp8",
})

YANDEX_NATIVE_API_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
YANDEX_OPENAI_BASE_URL = "https://ai.api.cloud.yandex.net/v1"


# ─── LLM ───────────────────────────────────────────────────────────────────────

def _is_openai_model(model: str) -> bool:
    base = model.split("/")[0]
    return base in OPENAI_API_MODELS


def _llm_auth_headers(api_key: str | None, iam_token: str | None) -> dict[str, str]:
    if not api_key and not iam_token:
        raise SystemExit("Нужен YANDEX_API_KEY или YANDEX_IAM_TOKEN в .env")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Api-Key {api_key}"
    else:
        headers["Authorization"] = f"Bearer {iam_token}"
    return headers


def _llm_via_native(
    text: str, *, api_key: str | None, iam_token: str | None, folder_id: str, model: str,
) -> str:
    """Вызов через нативный Yandex Foundation Models API (yandexgpt-lite, yandexgpt)."""
    headers = _llm_auth_headers(api_key, iam_token)

    if "/" in model:
        model_uri = f"gpt://{folder_id}/{model}"
    else:
        model_uri = f"gpt://{folder_id}/{model}/latest"

    payload = {
        "modelUri": model_uri,
        "completionOptions": {"stream": False, "temperature": 0.1, "maxTokens": 8000},
        "messages": [
            {"role": "system", "text": LLM_SYSTEM_PROMPT},
            {"role": "user", "text": text},
        ],
    }

    max_retries = 5
    for attempt in range(max_retries):
        r = requests.post(YANDEX_NATIVE_API_URL, headers=headers, json=payload, timeout=120)
        if r.status_code == 429:
            wait = min(2 ** attempt, 30)
            print(f"  rate limit, ждём {wait}с...", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"LLM API HTTP {r.status_code}: {r.text[:500]}")
        break
    else:
        raise RuntimeError("LLM API: превышено количество попыток (429)")

    data = r.json()
    alternatives = data.get("result", {}).get("alternatives", [])
    if not alternatives:
        raise RuntimeError(f"LLM API: пустой ответ: {data}")
    return alternatives[0].get("message", {}).get("text", "")


def _llm_via_openai(
    text: str, *, api_key: str | None, iam_token: str | None, folder_id: str, model: str,
) -> str:
    """Вызов через OpenAI-совместимый API Yandex (Qwen, DeepSeek и т.д.)."""
    import openai

    key = api_key or iam_token
    if not key:
        raise SystemExit("Нужен YANDEX_API_KEY или YANDEX_IAM_TOKEN в .env")

    client = openai.OpenAI(
        api_key=key,
        base_url=YANDEX_OPENAI_BASE_URL,
        project=folder_id,
    )

    if "/" in model:
        model_uri = f"gpt://{folder_id}/{model}"
    else:
        model_uri = f"gpt://{folder_id}/{model}/latest"

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model_uri,
                temperature=0.1,
                instructions=LLM_SYSTEM_PROMPT + "\n\n/no_think",
                input=text,
                max_output_tokens=100000,
            )
            result = response.output_text or ""
            if response.status == "incomplete":
                print(f" [WARN: incomplete, {response.usage.output_tokens} tokens]", end="", file=sys.stderr)
                if not result:
                    # Если совсем пусто — берём из reasoning
                    for item in response.output:
                        if hasattr(item, "content") and item.content:
                            for c in item.content:
                                if hasattr(c, "text") and c.text:
                                    result = c.text
                                    break
            return result
        except openai.RateLimitError:
            wait = min(2 ** attempt, 30)
            print(f"  rate limit, ждём {wait}с...", file=sys.stderr)
            time.sleep(wait)
        except openai.APIError as e:
            raise RuntimeError(f"LLM OpenAI API error: {e}")

    raise RuntimeError("LLM API: превышено количество попыток")


def llm_process_chunk(
    text: str,
    *,
    api_key: str | None,
    iam_token: str | None,
    folder_id: str,
    model: str,
) -> str:
    if _is_openai_model(model):
        return _llm_via_openai(text, api_key=api_key, iam_token=iam_token, folder_id=folder_id, model=model)
    return _llm_via_native(text, api_key=api_key, iam_token=iam_token, folder_id=folder_id, model=model)


def _chunk_by_sentences(text: str, max_len: int) -> list[str]:
    """
    Разбивает текст на чанки ТОЛЬКО по границам предложений (. ! ? + пробел).
    Не режет по \\n\\n, потому что двойные переносы могут быть фейковыми (разрывы страниц PDF).
    """
    text = text.strip()
    if len(text) <= max_len:
        return [text]

    # Находим все позиции концов предложений
    sentence_ends: list[int] = []
    for m in re.finditer(r'[.!?…»"]\s+(?=[А-ЯЁA-Z«"(])', text):
        sentence_ends.append(m.end())

    if not sentence_ends:
        # Если нет чётких границ — fallback на пробелы
        return chunk_text(text, max_len)

    parts: list[str] = []
    start = 0
    for end_pos in sentence_ends:
        if end_pos - start >= max_len and start < end_pos:
            # Текущий кусок достаточно большой — отрезаем
            # Ищем последнюю хорошую позицию до max_len
            best = start
            for ep in sentence_ends:
                if ep <= start:
                    continue
                if ep - start <= max_len:
                    best = ep
                else:
                    break
            if best > start:
                parts.append(text[start:best].strip())
                start = best
    # Остаток
    if start < len(text):
        remainder = text[start:].strip()
        if remainder:
            # Если остаток слишком большой, дорезаем
            if len(remainder) <= max_len:
                parts.append(remainder)
            else:
                parts.extend(chunk_text(remainder, max_len))

    return [p for p in parts if p]


def llm_process_text(
    text: str,
    *,
    api_key: str | None,
    iam_token: str | None,
    folder_id: str,
    model: str,
) -> str:
    """Обработка текста через LLM чанками (очистка + ударения + паузы + акценты)."""
    max_chunk = 1500 if _is_openai_model(model) else LLM_CHUNK_SIZE
    chunks = _chunk_by_sentences(text, max_chunk)
    parts: list[str] = []
    for i, chunk in enumerate(chunks):
        print(f"  LLM [{i+1}/{len(chunks)}]...", end="", flush=True)
        result = llm_process_chunk(
            chunk,
            api_key=api_key,
            iam_token=iam_token,
            folder_id=folder_id,
            model=model,
        )
        parts.append(result.strip())
        print(" OK")
        time.sleep(1.0)
    return "\n\n".join(parts)


# ─── Парсинг маркеров LLM → pydub ─────────────────────────────────────────────

_PAUSE_RE = re.compile(r'\[ПАУЗА:(\d+)мс\]')
_ACCENT_RE = re.compile(r'\[АКЦЕНТ\](.*?)\[/АКЦЕНТ\]')


def split_by_pauses(text: str) -> list[tuple[str, int]]:
    """
    Разбивает текст по маркерам [ПАУЗА:Nмс].
    Возвращает список (текстовый_фрагмент, пауза_после_в_мс).
    Последний фрагмент имеет паузу 0.
    """
    pieces: list[tuple[str, int]] = []
    last_end = 0

    for m in _PAUSE_RE.finditer(text):
        segment = text[last_end:m.start()].strip()
        pause_ms = int(m.group(1))
        if segment:
            pieces.append((segment, pause_ms))
        last_end = m.end()

    tail = text[last_end:].strip()
    if tail:
        pieces.append((tail, 0))

    return pieces if pieces else [("", 0)]


def strip_accent_markers(text: str) -> str:
    """Убирает маркеры [АКЦЕНТ]...[/АКЦЕНТ], оставляя текст внутри.
    Акценты влияют на разметку, но edge_tts не поддерживает SSML emphasis,
    поэтому просто оставляем текст как есть — ударения и паузы делают основную работу."""
    return _ACCENT_RE.sub(r'\1', text)


# ─── Конвертер маркеров → SSML (для SpeechKit) ────────────────────────────────

def markers_to_ssml(text: str) -> str:
    """Конвертирует наши маркеры в SSML для Yandex SpeechKit."""
    # [ПАУЗА:700мс] → <break time="700ms"/>
    result = _PAUSE_RE.sub(r'<break time="\1ms"/>', text)
    # [АКЦЕНТ]слово[/АКЦЕНТ] → <emphasis>слово</emphasis>
    result = _ACCENT_RE.sub(r'<emphasis>\1</emphasis>', result)
    return result


def synthesize_speechkit_chapter(
    text: str,
    output_path: Path,
    *,
    api_key: str | None,
    iam_token: str | None,
    folder_id: str,
    voice: str = "lera",
    emotion: str | None = "neutral",
    speed: float | None = None,
    pitch_shift: float | None = -37.0,
    pause_ms: int = 350,
) -> AudioSegment:
    """Синтезирует текст через Yandex SpeechKit с SSML-разметкой."""
    from pdf_audiobook_yandex import synthesize_long_text

    # Конвертируем маркеры в SSML
    ssml_text = markers_to_ssml(text)

    audio = synthesize_long_text(
        ssml_text,
        api_key=api_key,
        iam_token=iam_token,
        folder_id=folder_id or "",
        voice=voice,
        lang="ru-RU",
        emotion=emotion,
        speed=speed,
        pitch_shift=pitch_shift,
        pause_ms=pause_ms,
    )
    audio.export(str(output_path), format="mp3")
    return audio


# ─── edge_tts синтез ──────────────────────────────────────────────────────────

async def synthesize_fragment(text: str, voice: str, rate: str, pitch: str, volume: str) -> bytes:
    """Синтезирует текстовый фрагмент через edge_tts."""
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


async def synthesize_text_with_pauses(
    text: str,
    *,
    voice: str,
    rate: str,
    pitch: str,
    volume: str,
) -> AudioSegment:
    """Синтезирует текст с паузами (из маркеров LLM) через edge_tts + pydub."""
    if AudioSegment is None:
        raise SystemExit("Нужен pydub и ffmpeg.")

    # Убираем маркеры акцентов (edge_tts не поддерживает emphasis)
    text = strip_accent_markers(text)

    # Разбиваем по маркерам пауз
    pieces = split_by_pauses(text)

    combined = AudioSegment.silent(duration=0)
    for i, (fragment, pause_ms) in enumerate(pieces):
        if not fragment.strip():
            if pause_ms > 0:
                combined += AudioSegment.silent(duration=pause_ms)
            continue

        try:
            audio_bytes = await synthesize_fragment(fragment, voice, rate, pitch, volume)
            if audio_bytes:
                seg = AudioSegment.from_mp3(io.BytesIO(audio_bytes))
                combined += seg
        except Exception as e:
            print(f"    Ошибка синтеза фрагмента {i+1}: {e}", file=sys.stderr)
            continue

        if pause_ms > 0:
            combined += AudioSegment.silent(duration=pause_ms)

        await asyncio.sleep(0.3)

    return combined


async def synthesize_chapter(
    title: str,
    body: str,
    output_path: Path,
    *,
    voice: str,
    rate: str,
    pitch: str,
    volume: str,
) -> AudioSegment:
    audio = await synthesize_text_with_pauses(
        body, voice=voice, rate=rate, pitch=pitch, volume=volume,
    )
    audio.export(str(output_path), format="mp3")
    return audio


async def synthesize_chapters_parallel(
    chapters: list[tuple[str, str, Path]],
    *,
    voice: str,
    rate: str,
    pitch: str,
    volume: str,
    max_concurrent: int,
) -> list[AudioSegment]:
    semaphore = asyncio.Semaphore(max_concurrent)
    results: list[AudioSegment | None] = [None] * len(chapters)

    async def _process(idx: int, title: str, body: str, path: Path) -> None:
        async with semaphore:
            print(f"  Синтез [{idx+1}/{len(chapters)}]: {path.name}")
            audio = await synthesize_chapter(
                title, body, path,
                voice=voice, rate=rate, pitch=pitch, volume=volume,
            )
            results[idx] = audio
            print(f"  Готово [{idx+1}/{len(chapters)}]: {path.name}")

    tasks = [_process(i, t, b, p) for i, (t, b, p) in enumerate(chapters)]
    await asyncio.gather(*tasks)
    return [r for r in results if r is not None]


# ─── Извлечение текста из PDF ──────────────────────────────────────────────────

def extract_and_normalize(
    pdf_path: Path,
    start_page: int,
    end_page: int | None,
    *,
    keep_preamble: bool,
    include_parts: bool,
    no_join_caps: bool,
    no_cut_tail: bool,
) -> list[tuple[str, str]]:
    raw = extract_pdf_text(pdf_path, start_page, end_page)
    norm = normalize_for_tts(raw, join_spaced_caps=not no_join_caps)
    norm = strip_noise_lines(norm)
    norm = cut_reference_tail(norm, no_cut=no_cut_tail)
    return split_chapters(norm, keep_preamble=keep_preamble, include_parts=include_parts)


# ─── Сравнительный сэмпл двух моделей ─────────────────────────────────────────

def run_compare_sample(raw_text: str, api_key: str | None, iam: str | None, folder_id: str,
                       models: list[str], out_dir: Path, voice: str, rate: str, pitch: str, volume: str) -> None:
    """Прогоняет текст через несколько LLM, генерирует аудио из каждого."""
    out_dir.mkdir(parents=True, exist_ok=True)

    for model in models:
        safe_name = model.replace("/", "_")
        mp3_path = out_dir / f"sample_{safe_name}.mp3"
        text_path = out_dir / f"sample_{safe_name}.txt"

        # Пропускаем если уже готово
        if text_path.exists() and mp3_path.exists():
            print(f"\n{'='*60}")
            print(f"Модель: {model} — уже готово, пропускаем")
            print(f"  Текст: {text_path}")
            print(f"  Аудио: {mp3_path}")
            continue

        print(f"\n{'='*60}")
        print(f"Модель: {model}")
        print(f"{'='*60}")

        # LLM обработка
        processed = llm_process_text(
            raw_text,
            api_key=api_key,
            iam_token=iam,
            folder_id=folder_id,
            model=model,
        )

        # Точечные исправления ударений
        fixes = load_stress_fixes()
        if fixes:
            processed = apply_stress_fixes(processed, fixes)

        # Сохраняем текст
        safe_name = model.replace("/", "_")
        text_path = out_dir / f"sample_{safe_name}.txt"
        text_path.write_text(processed, encoding="utf-8")
        print(f"  Текст: {text_path}")

        # Генерируем аудио (edge_tts)
        if AudioSegment is None:
            print("  Аудио пропущено (нет pydub/ffmpeg)")
            continue

        mp3_edge = out_dir / f"sample_{safe_name}_edge.mp3"
        if not mp3_edge.exists():
            print(f"  Синтез edge_tts...", end="", flush=True)
            audio = asyncio.run(synthesize_text_with_pauses(
                processed, voice=voice, rate=rate, pitch=pitch, volume=volume,
            ))
            audio.export(str(mp3_edge), format="mp3")
            duration_sec = len(audio) / 1000
            print(f" OK ({duration_sec:.1f}с)")
            print(f"  Аудио edge_tts: {mp3_edge}")
        else:
            print(f"  edge_tts: уже готово — {mp3_edge}")

        # SpeechKit отключён — используем только edge_tts


# ─── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="PDF → LLM-разметка → edge_tts → MP3")
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("output_edge"))
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--start-page", type=int, default=0)
    parser.add_argument("--end-page", type=int, default=None)
    parser.add_argument("--keep-preamble", action="store_true")
    parser.add_argument("--include-parts", action="store_true")
    parser.add_argument("--no-cut-tail", action="store_true")
    parser.add_argument("--no-join-caps", action="store_true")

    parser.add_argument("--voice", default=VOICE)
    parser.add_argument("--rate", default=RATE)
    parser.add_argument("--pitch", default=PITCH)
    parser.add_argument("--volume", default=VOLUME)
    parser.add_argument("--chapter-pause-ms", type=int, default=CHAPTER_PAUSE_MS)

    parser.add_argument("--llm-model", default="yandexgpt-lite")
    parser.add_argument("--compare-sample", action="store_true",
                        help="Сравнить 2 модели на сэмпле (текст + аудио)")
    parser.add_argument("--compare-models", default="yandexgpt-lite,qwen3.5-35b-a3b",
                        help="Модели для сравнения через запятую")
    parser.add_argument("--sample-pages", default="5-8")

    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT_CHAPTERS)
    parser.add_argument("--merged-name", default="00_полная_книга.mp3")

    args = parser.parse_args()
    load_env(args.env_file)

    api_key = os.environ.get("YANDEX_API_KEY") or None
    iam = os.environ.get("YANDEX_IAM_TOKEN") or None
    folder_id = os.environ.get("YANDEX_FOLDER_ID", "")

    # ─── Режим сравнения сэмплов ──────────────────────────────────────────
    if args.compare_sample:
        if not folder_id:
            print("Нужен YANDEX_FOLDER_ID в .env", file=sys.stderr)
            sys.exit(1)

        parts = args.sample_pages.split("-")
        start_page = int(parts[0])
        end_page = int(parts[1]) + 1 if len(parts) > 1 else start_page + 3

        print("Извлечение текста из PDF...")
        raw = extract_pdf_text(args.pdf, start_page, end_page)
        norm = normalize_for_tts(raw, join_spaced_caps=True)
        norm = strip_noise_lines(norm)
        print(f"Извлечено {len(norm)} символов")

        # Сохраняем сырой текст для сравнения
        args.out_dir.mkdir(parents=True, exist_ok=True)
        raw_path = args.out_dir / "sample_raw.txt"
        raw_path.write_text(norm, encoding="utf-8")
        print(f"Сырой текст (до LLM): {raw_path}")

        models = [m.strip() for m in args.compare_models.split(",")]
        run_compare_sample(
            norm, api_key, iam, folder_id, models,
            args.out_dir, args.voice, args.rate, args.pitch, args.volume,
        )

        print(f"\n{'='*60}")
        print("Сравнение готово!")
        print(f"Файлы в: {args.out_dir}")
        print("Прослушайте оба аудио и выберите лучшую модель.")
        return

    # ─── Полный запуск ─────────────────────────────────────────────────────
    if not folder_id:
        print("Нужен YANDEX_FOLDER_ID в .env", file=sys.stderr)
        sys.exit(1)

    start_page = args.start_page
    end_page = args.end_page

    # Этап 1: Извлечение
    print("=" * 60)
    print("Этап 1: Извлечение текста из PDF")
    print("=" * 60)

    chapters = extract_and_normalize(
        args.pdf, start_page, end_page,
        keep_preamble=args.keep_preamble,
        include_parts=args.include_parts,
        no_join_caps=args.no_join_caps,
        no_cut_tail=args.no_cut_tail,
    )
    print(f"Найдено глав: {len(chapters)}")
    for i, (title, body) in enumerate(chapters):
        print(f"  {i+1}. {title[:60]}... ({len(body)} символов)")

    # Этап 2: LLM обработка
    print(f"\n{'='*60}")
    print(f"Этап 2: LLM обработка ({args.llm_model})")
    print("=" * 60)

    processed_chapters: list[tuple[str, str]] = []
    for i, (title, body) in enumerate(chapters):
        print(f"\nГлава {i+1}/{len(chapters)}: {title[:50]}...")
        processed = llm_process_text(
            body,
            api_key=api_key,
            iam_token=iam,
            folder_id=folder_id,
            model=args.llm_model,
        )
        processed_chapters.append((title, processed))

    # Сохраняем текст
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_dir = args.out_dir / "text_chapters"
    text_dir.mkdir(parents=True, exist_ok=True)

    for idx, (title, body) in enumerate(processed_chapters, start=1):
        fn = slug_title(title, idx) + ".txt"
        (text_dir / fn).write_text(body, encoding="utf-8")
    print(f"Текст сохранён: {text_dir}")

    if args.text_only:
        print("--text-only: озвучка пропущена.")
        return

    # Этап 3: Синтез
    if AudioSegment is None:
        print("Нужен pydub и ffmpeg.", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"Этап 3: Синтез edge_tts ({args.voice})")
    print(f"  rate={args.rate}, pitch={args.pitch}")
    print("=" * 60)

    chapter_data = [
        (title, body, args.out_dir / (slug_title(title, idx) + ".mp3"))
        for idx, (title, body) in enumerate(processed_chapters, start=1)
    ]

    if len(processed_chapters) <= 2:
        audios: list[AudioSegment] = []
        for title, body, path in chapter_data:
            print(f"  Синтез: {path.name}")
            audio = asyncio.run(synthesize_chapter(
                title, body, path,
                voice=args.voice, rate=args.rate, pitch=args.pitch, volume=args.volume,
            ))
            audios.append(audio)
    else:
        print(f"  Параллельно: до {args.max_concurrent} глав")
        audios = asyncio.run(synthesize_chapters_parallel(
            chapter_data,
            voice=args.voice, rate=args.rate, pitch=args.pitch, volume=args.volume,
            max_concurrent=args.max_concurrent,
        ))

    # Склейка
    if audios:
        chapter_gap = AudioSegment.silent(duration=args.chapter_pause_ms)
        merged = AudioSegment.silent(duration=0)
        for i, audio in enumerate(audios):
            merged += audio
            if i < len(audios) - 1:
                merged += chapter_gap

        merged_path = args.out_dir / args.merged_name
        merged.export(str(merged_path), format="mp3")
        total_min = len(merged) / 1000 / 60
        print(f"\nОбъединённый файл: {merged_path} ({total_min:.1f} мин)")

    print("\nГотово!")


if __name__ == "__main__":
    main()
