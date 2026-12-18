# Filament Challenge 2026 · Трек A

Сегментация филаментов на изображениях флуоресцентной микроскопии. Цель эксперимента — сравнить порог Оцу (A0) с вычитанием плавного фона перед тем же порогом (A1).

Реализованы загрузка и [сегментация](reports/segmentation.md). [Оценка и проверка масок](README_METRICS.md) · [результаты validation](reports/metrics.md). [Итоговый test](reports/test.md) завершён. В config.json и configs/final.json зафиксирован A1_15. Базовый A0 доступен в configs/a0.json.

| Участник | Файлы | Задача |
|---|---|---|
| 1 · sasha | src/data_io.py, download_data.py, prepare_data.py, split.csv, reports/data.md | Подготовка данных и проверка разметки в отдельной ветке sasha |
| 2 | src/segment.py, predict.py, config.json | A0/A1 и обработка папки без эталонов |
| 3 | src/metrics.py, evaluate.py, results/ | Метрики, выбор параметров, таблицы per_record.csv и summary.csv |
| 4 | src/visualize.py, visualize.py, reports/report.md | Иллюстрации, реальные данные, отчёт и проверка воспроизводимости |

## Начало работы

Клонируйте репозиторий и создайте свою ветку от актуальной main. Например, для участника 2 выполните git switch -c segmentation. Для 3 и 4 подойдут metrics и report. Каждый добавляет зависимости в requirements.txt и тесты в tests/test_имя.py. Изменения отправляйте через Pull Request в main. После слияния sasha обновите свою ветку командами git fetch origin и git merge origin/main.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python predict.py --help
.\.venv\Scripts\python evaluate.py --help
.\.venv\Scripts\python visualize.py --help
~~~

Используем Python 3.11. В ветке sasha и после её слияния инструкции по получению данных находятся в README_DATA.md. Данные и предсказания остаются локально. До слияния для интеграции можно выполнить git fetch origin и git merge origin/sasha в своей рабочей ветке.

## Как соединяются модули

1. read_stack(record_id, root="data") возвращает uint16 (T, Y, X). Для реальной записи ID равен "real". Кадры нумеруются с нуля. read_masks возвращает bool только для синтетики.
2. segment(frame, config) получает двумерный кадр и словарь, возвращает bool той же формы. predict.py принимает --input, --config, --output. Внутренний путь для обмена — predictions/A0/S0002.tif и аналогично для A1, uint8 0/1 по страницам. Для сдачи сверить формат с техническим приложением.
3. evaluate.py принимает --data, --predictions, --splits, --output. Сначала проверить ID, число и размеры кадров. score_record получает два булевых стека, суммирует TP, FP и FN по записи. Возвращает dice, iou, precision, recall. При двух пустых масках Dice и IoU равны 1. Неопределённые Precision и Recall исключаем из среднего с указанием числа записей. Правила организатора приоритетны.
4. visualize.py принимает --data, --predictions, --output. На синтетике показать FP и FN, на реальной записи кадры 0, 14, 29 без расчёта метрик.

## Иллюстрации для отчёта

Из корня проекта в PowerShell. Нужны реальная серия и четыре архива из sources.json.
Для повторной сегментации выберите новую папку предсказаний в обеих командах.

~~~powershell
.\.venv\Scripts\python -c "from download_data import fetch; import sys; sys.exit(0 if all(fetch(n) for n in ['motility_assay_sequence_01.tif','S0002.zip','S0012.zip','S0019.zip','S0064.zip']) else 1)"
.\.venv\Scripts\python predict.py --input data --config configs/final.json --output predictions/final
.\.venv\Scripts\python visualize.py --data data --predictions predictions/final --output results/figures
~~~

Первая команда скачивает только перечисленные файлы. Вторая обрабатывает все записи из data.
Для одной реальной серии укажите в predict.py вход data/motility_assay_sequence_01.tif.
Для повторной отрисовки уже рассчитанных масок достаточно последней команды.

- real_overview.png показывает кадры 0, 14 и 29 реальной серии, real_neighbors.png — кадры 13–15. Бирюзовым выделено предсказание. Границы серой шкалы — процентили 1 и 99,9 по всей серии. Они влияют только на отображение.
- Для каждой синтетической записи строится карта ошибок по эталону mask.tif на кадре 14 (для более короткой записи берётся последний кадр). Цвета и легенда совпадают с картами из src/figures.py.

## Динамика реальной серии

После получения масок запустите из корня проекта в PowerShell

~~~powershell
.\.venv\Scripts\python analyze_real.py --data data --predictions predictions/final --output results/real
~~~

Скрипт читает motility_assay_sequence_01.tif из обоих каталогов. В results/real сохраняются графики dynamics.png и таблица per_frame.csv. Каждая строка содержит номер кадра с нуля, среднее и 99-й перцентиль яркости, площадь маски в пикселях и процентах, изменение площади относительно предыдущего кадра (delta_px, первая строка пустая), число 8-связных областей и число и площадь областей до 10 пикселей включительно. Изменение площади не показывает перемещение объектов. [Интерпретация результатов](reports/report.md#реальные-данные).

## Протокол эксперимента

Используем [split.csv](split.csv) и [описание групп](reports/data.md). Поле split принимает train (36 записей для исследования и замеров), validation (18 для подбора), test (18 для итогового сравнения). Не объединять train и validation при выборе параметров. Старые dev/val и результаты по ним не использовать. Для пилотного запуска взять первые две записи train. Проверка опубликованных результатов без датасета и без запуска сегментации — `python -m pytest -q tests/test_validation.py`.

Основные обозначения — A0 и A1. Для старых конфигураций поддерживаются M0 и M1. Сглаживание σ = 1 px, у A1 сравнить фон σ = 15 и 30 px. Параметры выбираем только на validation по среднему Dice с равным весом записей. При равенстве выбираем A0. После фиксации конфигурации однократно сравниваем A0 и лучший A1 на test независимо от победителя. Контрольные данные храним отдельно. В отчёте фиксируем вклад каждого и использование ИИ.
