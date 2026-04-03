# PDF to Audiobook

Конвертер PDF-книг в аудиокниги с помощью LLM-обработки текста и нейросетевого синтеза речи.

LLM (YandexGPT) очищает артефакты PDF, расставляет ударения на именах и терминах, размечает паузы и смысловые акценты. Затем edge_tts (Microsoft) озвучивает подготовленный текст.

## Как это работает

```
PDF-файл
  │
  ▼
[1] Извлечение текста (pypdf)
    Парсинг страниц, нормализация, разбиение на главы
  │
  ▼
[2] LLM-обработка (YandexGPT Pro / Lite)
    Очистка артефактов PDF (колонтитулы, слипшиеся слова, разрывы)
    Расстановка ударений на именах и терминах
    Разметка пауз [ПАУЗА:700мс] и акцентов [АКЦЕНТ]...[/АКЦЕНТ]
  │
  ▼
[3] Точечные исправления (stress_dict.json)
    Замена слов, где LLM стабильно ошибается с ударениями
  │
  ▼
[4] Синтез речи (edge_tts, голос ru-RU-SvetlanaNeural)
    Параллельная озвучка глав (до 5 одновременно)
    Вставка пауз через pydub
  │
  ▼
MP3-файлы по главам + объединённый файл
```

## Требования

- Python 3.10+
- ffmpeg (нужен для pydub, склейки аудио и вставки пауз)
- API-ключ Yandex Cloud (для LLM-обработки текста)

## Установка

```bash
git clone <url> && cd pdf-audiobook
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Установите ffmpeg, если его нет:

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows (через chocolatey)
choco install ffmpeg
```

Создайте файл `.env` с ключами Yandex Cloud:

```bash
cp config.example.env .env
# Отредактируйте .env — впишите YANDEX_API_KEY и YANDEX_FOLDER_ID
```

Получение ключей:
1. Зайдите в [Yandex Cloud Console](https://console.yandex.cloud/)
2. Создайте сервисный аккаунт с ролью `ai.languageModels.user`
3. Создайте API-ключ для этого аккаунта
4. Folder ID виден в URL консоли: `.../folders/<FOLDER_ID>`

## Использование

### Сэмпл для сравнения моделей

Прогоняет несколько страниц через разные LLM-модели, генерирует аудио для каждой -- удобно для выбора лучшей модели перед полным запуском:

```bash
python pdf_audiobook_edge.py \
  --pdf book.pdf \
  --compare-sample \
  --sample-pages 5-8 \
  --compare-models "yandexgpt-lite,yandexgpt"
```

### Полная книга

```bash
python pdf_audiobook_edge.py \
  --pdf book.pdf \
  --llm-model yandexgpt \
  --keep-preamble \
  --include-parts
```

### Только текст (без озвучки)

Полезно для проверки LLM-разметки перед синтезом:

```bash
python pdf_audiobook_edge.py \
  --pdf book.pdf \
  --llm-model yandexgpt-lite \
  --text-only
```

### Диапазон страниц

```bash
python pdf_audiobook_edge.py \
  --pdf book.pdf \
  --start-page 10 \
  --end-page 50 \
  --llm-model yandexgpt
```

## Параметры CLI

| Параметр | По умолчанию | Описание |
|---|---|---|
| `--pdf` | *(обязательный)* | Путь к PDF-файлу |
| `--out-dir` | `output_edge` | Папка для результатов |
| `--env-file` | `.env` | Путь к файлу с ключами |
| `--start-page` | `0` | Начальная страница (0-indexed) |
| `--end-page` | до конца | Конечная страница |
| `--llm-model` | `yandexgpt-lite` | Модель LLM (`yandexgpt-lite`, `yandexgpt`, `qwen3.5-35b-a3b-fp8` и др.) |
| `--voice` | `ru-RU-SvetlanaNeural` | Голос edge_tts |
| `--rate` | `-10%` | Скорость речи |
| `--pitch` | `-5Hz` | Высота голоса |
| `--volume` | `+0%` | Громкость |
| `--chapter-pause-ms` | `2000` | Пауза между главами (мс) |
| `--max-concurrent` | `5` | Макс. параллельных глав при синтезе |
| `--keep-preamble` | `false` | Включить текст до первой главы |
| `--include-parts` | `false` | Включить заголовки частей как отдельные главы |
| `--no-cut-tail` | `false` | Не обрезать примечания/библиографию в конце |
| `--no-join-caps` | `false` | Не склеивать разрядку (р а з р я д к а) |
| `--text-only` | `false` | Только LLM-обработка, без синтеза речи |
| `--compare-sample` | `false` | Режим сравнения моделей |
| `--compare-models` | `yandexgpt-lite,qwen3.5-35b-a3b` | Модели для сравнения (через запятую) |
| `--sample-pages` | `5-8` | Страницы для сэмпла |
| `--merged-name` | `00_полная_книга.mp3` | Имя объединённого файла |

## Стоимость

| Компонент | Стоимость |
|---|---|
| LLM (YandexGPT Pro) | ~$5 за 500 страниц |
| LLM (YandexGPT Lite) | дешевле, но качество ниже |
| TTS (edge_tts) | бесплатно |
| TTS (Yandex SpeechKit) | платно, альтернативный вариант в `pdf_audiobook_yandex.py` |

**Бесплатные кредиты:** Yandex AI Studio дает 4000 руб. бесплатных кредитов при регистрации -- этого хватает и на LLM-обработку, и на SpeechKit TTS (если захотите попробовать).

**Выбор голоса:** По результатам тестирования голос ru-RU-SvetlanaNeural (edge_tts, Microsoft) звучит лучше, чем Lera (Yandex SpeechKit). Edge_tts при этом бесплатен. Рекомендуемые настройки: `rate="-8%"`, `pitch="-5Hz"`.

## Словарь ударений (stress_dict.json)

Файл `stress_dict.json` содержит точечные исправления для слов, где LLM или TTS стабильно ошибается с ударением. Формат:

```json
{
    "_comment": "Точечные исправления -- слова где LLM/TTS стабильно ошибается",
    "Таро": "Та-ро\u0301",
    "таро": "та-ро\u0301"
}
```

Как добавить новое слово:

1. Прослушайте сгенерированное аудио и найдите слово с неправильным ударением
2. Добавьте запись в `stress_dict.json`: ключ -- слово как есть, значение -- исправленный вариант
3. Для edge_tts используйте символ ударения U+0301 после ударной гласной: `о\u0301`
4. Трюк с дефисом (`Та-ро́`) помогает edge_tts правильно разбить слово на слоги
5. Записи с ключом, начинающимся на `_`, игнорируются (можно использовать для комментариев)

## Альтернативный TTS: Yandex SpeechKit

В файле `pdf_audiobook_yandex.py` есть вариант с озвучкой через Yandex SpeechKit (голос Lera). Он поддерживает SSML-разметку (паузы, emphasis), но:
- платный (входит в бесплатные кредиты Yandex AI Studio)
- по субъективной оценке голос Svetlana (edge_tts) звучит естественнее

## Структура проекта

```
pdf_audiobook_edge.py      # Основной скрипт: PDF -> LLM -> edge_tts -> MP3
pdf_audiobook_yandex.py    # Утилиты парсинга PDF + альтернативный TTS (SpeechKit)
stress_dict.json           # Словарь точечных исправлений ударений
requirements.txt           # Python-зависимости
config.example.env         # Шаблон .env с ключами Yandex Cloud
.gitignore                 # Игнорируемые файлы
```

## Лицензия

MIT
