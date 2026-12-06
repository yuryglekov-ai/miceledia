Скрипты, с помощью которых были получены модель и данные (Python 3, PyTorch, open_clip, onnxruntime):
`embed.py` (эмбеддинги видов по названиям), `export.py` + `quant2.py` (экспорт BioCLIP в ONNX и int8-квантование), `inat.py` (скачивание эталонных фото iNaturalist), `build.py` (сборка `data/emb.bin`, подбор весов и температуры), `fresh.py` + `evalrun.js` + `evalan.py` (проверка точности на новых фото).
Пути в скриптах относятся к рабочей папке автора; поправьте `common.py` под себя. Сами фото iNaturalist в репозиторий не входят.
