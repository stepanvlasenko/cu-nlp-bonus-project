# Детектор нейрослопа в вебе

[Отчет](REPORT.md) · [Веса на Google Drive](https://drive.google.com/drive/folders/1r64HHch4foxB9Ngl5SiW7VZIz8aPL3bO?usp=sharing) · [Датасет](data/pairs.parquet) · [Карточка данных](data/CARD.md) · [Доли по годам](cc_share.csv)

На вход получаю текст страницы. Если его написала, переписала или пересказала LLM, ставлю 1. Если писал человек, ставлю 0.

По итогу взял две Qwen3, 4B Instruct и 8B Base. Спросил у 4B напрямую, кто написал текст, получил PR-AUC 0.229. Зато на внутренних представлениях обеих моделей получилось обучить хорошие классификаторы. К ним добавил CatBoost на фичах стиля. На пяти отложенных фолдах без утечки получил **PR-AUC 0.985 и F1 0.944**. Все замеры и разбор ошибок собрал в [отчете](REPORT.md).

## Как получить разметку

Если нужен только `predictions.csv`, то ничего обучать и генерить не надо. Распаковываем `slop_project.zip`, переходим в `slop/`, кладем туда `input.jsonl`. Дальше все команды запускаю из этой директории.

### Что нужно для запуска

Я запускал на Linux, Python 3.12.16, CUDA 12.8 и PyTorch 2.11.0+cu128. В Slurm брал одну A100 80 ГБ, 5 CPU и 48 ГиБ RAM. Обе модели прогоняю по очереди на одной видеокарте. Нужен совместимый драйвер NVIDIA. Под окружение и чекпоинты я бы оставил 45 ГБ на диске.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Откуда взять веса

В `slop_project.zip` я уже положил свои веса в [weights/](weights/). Те же файлы можно [скачать отдельно с Google Drive](https://drive.google.com/file/d/1z9SYDMWhFhfpUQ01Y0BIy7pfuBEp1XZe/view?usp=drivesdk). Если папки `weights/` нет, кладем `weights.zip` в `slop/` и оттуда запускаем `python -m zipfile -e weights.zip .`

- [q3.safetensors](weights/q3.safetensors) и [eight.safetensors](weights/eight.safetensors) содержат классификаторы, которые я обучил поверх 4B и 8B соответственно.
- [style.cbm](weights/style.cbm) и [config.json](weights/config.json) нужны для CatBoost, смешивания скоров и выбора метки.
- [crawl.cbm](weights/crawl.cbm) использовал отдельно для исследования Common Crawl.

Проверяем свои веса и один раз скачиваем [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) и [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base). Обе модели суммарно весят около 24.5 ГБ. Конкретные ревизии зафиксировал в [download.py](download.py).

```bash
sha256sum -c weights/SHA256SUMS
python download.py q3 eight
```

Чекпоинты появятся в `models/q3/` и `models/eight/`. Дальше весь инференс работает локально, интернет и внешние API не нужны.

### Команда для приватного теста

```bash
python predict.py --input input.jsonl --output predictions.csv
```

У меня на кластере та же команда через Slurm выглядела бы так.

```bash
srun -p gpu -N1 -n1 --gres=gpu:1 -c5 --mem=48G -t 00:30:00 python predict.py --input input.jsonl --output predictions.csv
```

На входе JSONL в UTF-8. Одна строка на документ, оба поля строковые, `id` уникальный.

```json
{"id":"0001","text":"Текст страницы"}
```

На выходе CSV с колонками `id,score,pred`. Порядок документов и исходные `id` сохраняю. Чем больше `score`, тем вероятнее генерация. `pred` равен 1, если скор больше или равен порогу из конфига.

**Зачем подавать файл целиком?** На паблике у всех 3120 человеческих текстов в конце есть `\n`, у всех 993 генераций его нет. Речь про последний символ внутри поля `text`. Для самих моделей я убираю пробелы и переводы строк по краям. Уже получив скоры, смотрю по всему файлу, насколько они согласуются с наличием или отсутствием перевода строки. От этого зависит вес поправки и, как следствие, скор отдельно взятой страницы.

Если у всех текстов заранее сделали `strip()`, в логе будет `format_weight 0.0`. В таком случае разметку целиком определяет ансамбль. На текстах из другой выгрузки или для разметки по одной странице я бы сразу добавлял `--clean`. Чтобы получить оба варианта за один прогон, есть `--clean-output clean.csv`.

## Как повторить замеры

Для начала можно прогнать [семпл](sample_input.jsonl). Вот [что у меня получилось](results/final/sample.csv).

```bash
python predict.py --input sample_input.jsonl --output sample_predictions_local.csv
```

Для всего паблика сначала собираю JSONL из `public.parquet`. В `predictions.csv` получу обычную разметку, в `clean.csv` предикты без поправки.

```bash
python prepare.py
python predict.py --input work/public.jsonl --output predictions.csv --clean-output clean.csv
python evaluate.py --labels public.parquet --predictions predictions.csv --out metrics.json
python evaluate.py --labels public.parquet --predictions clean.csv
```

Тут есть нюанс. Эти веса я обучал на всем паблике. Если хочется воспроизвести **0.985 и 0.944 из отчета**, нужно взять предикты на отложенных фолдах. Для каждого документа их делала модель, у которой вся группа этого документа была удалена из обучения. Первой командой считаю метрики без утечки, второй с учетом последнего символа.

```bash
python evaluate.py --labels public.parquet --predictions results/public/ensemble.csv
python evaluate.py --labels public.parquet --predictions results/public/adaptive.csv
```

На 3 тыс. документов у меня ушло 165.62 с и 165.51 с за два запуска, с учетом старта Python. Файлы совпали побайтно. Весь паблик прогнал за 225.59 с. [Замеры](results/final/benchmark.json) делал на одной A100.

## Как повторить обучение

Если интересны только цифры, есть [таблица по паблику](results/public_metrics.csv), [по моим парам](results/pairs_metrics.csv), [по незнакомым генераторам](results/leave_one_out.csv), [разбор ошибок](results/errors.csv) и [доли генераций по годам и тематикам](cc_share.csv). Про источники, промпты, лицензии и сплиты написал в [карточке датасета](data/CARD.md).

Из сохраненных результатов можно заново собрать таблицы и графики и прогнать проверки. GPU для этого не нужна.

```bash
python compare.py summary public
python compare.py summary pairs
python cc.py table
python charts.py
python verify.py
```

Для повторного обучения лучше взять отдельную копию проекта с пустой папкой `work/`. В ней кешируются в том числе представления отдельных токенов. В `weights/` и `results/` перезапишутся веса и результаты. Под все эксперименты с кешами я бы оставил около 130 ГБ. Контрольные суммы в архиве относятся к приложенным весам до повторного обучения.

Чтобы повторить эксперименты **на тех же данных**, докачиваем остальные модели. Пары, сплиты и фичи для годовых срезов уже есть в `data/`. Основной seed 710.

```bash
python download.py e5 base small q3 eight mistral
python reproduce.py --validate
```

Если собирать и генерить данные **с нуля**, дополнительно понадобятся интернет и файловая система с поддержкой разреженных файлов. При повторном семплировании генерации могут отличаться. Этот вариант тоже запускаем в чистой копии.

```bash
python download.py e5 base small q3 eight q25 mistral
python reproduce.py --collect --generate --validate
```

Порядок запуска отдельных экспериментов оставил в [reproduce.py](reproduce.py). С `--validate` в конце обучаются классификаторы на всем паблике и проверяется инференс на семпле, крайних длинах текстов, 3 тыс. документов дважды и всей публичной выборке.
