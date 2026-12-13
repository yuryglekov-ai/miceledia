# Miceledia: обзор для разработчика / ИИ-ассистента

Офлайн PWA-дневник сбора грибов для iPhone. Без сервера, аккаунтов и сборки: чистые статические файлы.

## Файлы
- `index.html` — всё приложение (CSS + JS в одном файле): роутинг (start/home/list/detail/scan/stats/add), каталог (`RAW`, 219 видов "ru|lat|ed|season|desc", коды съедобности e/c/i/p/d), хранилище `Store` (IndexedDB `miceledia`/`kv`, запасной localStorage), заставка, тема «Ночной бор» (CSS-переменные).
- `ml.js` — определение по фото на устройстве: onnxruntime-web (WASM), модель BioCLIP (int8) собирается из `model/vis.onnx.part1..4`; предобработка как у CLIP (bicubic-resize в стиле Pillow, center crop 224); оценка = смесь zero-shot по текстовым эмбеддингам и kNN по эталонным фото (`data/emb.bin`, `data/meta.json`), softmax T=50.
- `sw.js` — service worker: предкэш всех файлов из `files.json`, версия кэша `VERSION` (повышать при каждом изменении!).
- `manifest.webmanifest`, `icons/` — установка на экран «Домой».
- `images.json` + `img/1|2|3/` — фото грибов из Wikipedia/Commons (авторы в `CREDITS.md`).
- `ort/` — onnxruntime-web, `model/` — части ONNX-модели, `data/` — эмбеддинги.
- `tools/` — Python-скрипты подготовки данных (экспорт модели, квантизация, эмбеддинги, оценка точности); см. `tools/README.md`.

## Запуск и проверка
`python3 -m http.server 8000` в корне, открыть http://localhost:8000 (service worker работает на localhost). Тестировалось Playwright (эмуляция iPhone, офлайн-режим), на реальном iPhone — пользователем вручную.

## Ограничения и известные особенности
- Точность определения ~57% top-1 на свежих фото; автодобавление только при уверенности ≥90% и без ядовитых видов в топ-3; для ядовитых показывается предупреждение.
- Данные пользователя (`finds`: {sid, qty, ts, thumb, photos?, manual?}) лежат только на устройстве; есть экспорт/импорт JSON во вкладке статистики.
- Деплой: GitHub Pages из ветки main (https://yuryglekov-ai.github.io/miceledia/). После правок поднять `VERSION` в `sw.js`, добавить новые файлы в `files.json`.
- Экран карточки гриба (`renderDetail`) позволяет загрузить до 5 своих фото и количество (состояние `Det`) и добавить в «Собранные».
