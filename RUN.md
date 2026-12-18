# Code&Brew · Воспроизведение сегментации

Трек A, Filament Challenge 2026. [Отчёт](reports/report.md) · [Зафиксированные параметры](configs/final.json) · [Примеры](results/figures/).

## 1. Окружение

Windows x64, PowerShell, Python 3.12.16, CPU. GPU и веса не требуются. Для установки и загрузки открытых данных нужны интернет и curl в PATH. Рекомендуется 4 ГБ свободной оперативной памяти и 2 ГБ на диске для полного набора и окружения. Скрипт обрабатывает записи по очереди, каждую держит в памяти целиком. На машине команды полный запуск для пяти записей по 30 кадров занял около 3,3 с с чтением и записью. Время зависит от компьютера.

Распакуйте ZIP в новую папку. Все команды выполняйте в ней, рядом с predict.py. Если Python 3.12 доступен как python, выполните

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

Альтернативная установка через uv при наличии Python 3.12

```powershell
uv venv --python 3.12 .venv
$py = ".\.venv\Scripts\python.exe"
uv pip install --python $py -r requirements.txt
```

## 2. Проверка на двух открытых записях

Запускайте в чистой папке проекта. Код загрузки сверяет MD5 с sources.json. Если данные уже скачаны, положите S0002.zip и motility_assay_sequence_01.tif в data без распаковки ZIP и пропустите первую команду.

```powershell
& $py -c "from download_data import fetch; import sys; sys.exit(0 if all(fetch(n) for n in ['S0002.zip','motility_assay_sequence_01.tif']) else 1)"
& $py -m pytest -q
& $py predict.py --input data --config configs/final.json --output predictions/demo
& $py visualize.py --data data --predictions predictions/demo --output reproduction/figures
& $py analyze_real.py --data data --predictions predictions/demo --output reproduction/real
```

Ожидаются два стека масок в predictions/demo, карта ошибок S0002_14.png, две панели реальной серии, график dynamics.png и таблица per_frame.csv из 30 строк. Чтобы воспроизвести остальные карты раздела 4, добавьте S0012.zip, S0019.zip и S0064.zip по [инструкции](README.md) и выберите новый путь для масок.

Проверка S0002 по пикселям в порядке кадр, строка, столбец, без заголовков TIFF

```powershell
& $py -c "import hashlib; from src.data_io import read_tiff; a=read_tiff('predictions/demo/S0002.tif'); print(a.shape, a.sum(), hashlib.sha256(a.tobytes()).hexdigest())"
```

Ожидаются форма (30, 512, 512), сумма 146545 и SHA-256 `c78f39b38947cedef419aad3b6e3112b3962c4ae61892df6649d34c803218a70`.

## 3. Новые изображения без разметки

В отдельную папку incoming поместите только исходные полутоновые TIFF uint16. Одна запись — один ID.tif или ID/stack.tif. Идентификаторы должны быть уникальны. Допустим один кадр или стек с осью времени первой. Файлы mask.tif и centerline.tif пропускаются. Для контроля используйте отдельную копию сданного решения и не меняйте параметры.

```powershell
& $py check_control.py incoming
& $py predict.py --input incoming --config configs/final.json --output predictions/control
& $py -m src.check_masks --inventory reports/control.csv --masks predictions/control --report reports/mask_check.csv
```

Результат — один ID.tif на запись, uint8 со значениями 0 (фон) и 1 (филамент), исходное разрешение и порядок страниц. Это внутренний формат. Перед отправкой результатов на контроль сверить с техническим приложением организатора. Оценка по разметке для запуска не нужна. Папку вывода держите вне входной. При повторном запуске выбирайте новый путь, существующие маски защищены от перезаписи.

## 4. Протокол расчёта

A1_15 использует сглаживание σ = 1 пиксель, вычитание фона σ = 15 пикселей и порог Оцу для каждого кадра. Инверсия отключена. Генератор случайных чисел при предсказании не используется. Seed 42 применялся при формировании [списка записей](split.csv).

Готовые таблицы находятся в results/validation и results/test. Для сверки таблиц достаточно тестов из раздела 2. Для повторного расчёта по всем 72 записям скачайте полный набор командой `& $py download_data.py` и следуйте [протоколу оценки](README_METRICS.md). Для test используйте сохранённый results/validation/run.json и отдельный выходной каталог. Время выполнения может отличаться.
