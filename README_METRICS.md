# Трек A · Оценка по записям

Запускайте из корня проекта после установки requirements.txt. Данные и разбиение описаны в [README_DATA.md](README_DATA.md). Тесты запускаются командой `python -m unittest discover -s tests -v`.

## Оценить готовые предсказания

В predictions/M0/ и predictions/M1/ нужны файлы вида S0002.tif. Один файл содержит все страницы одной записи в исходном порядке, uint8 со значениями 0 и 1. Индекс кадра начинается с нуля. Код проверяет наличие каждого выбранного ID, размер и число страниц. Перестановку страниц внутри корректного TIFF по форме обнаружить нельзя.

~~~powershell
python evaluate.py --data data --predictions predictions --splits splits.csv --split pilot --output results/pilot
python evaluate.py --data data --predictions predictions --splits splits.csv --split dev --output results/dev
~~~

Проба pilot читает первые две записи dev. Для нескольких вариантов M1 передайте также --configs variants.json. Ключи JSON соответствуют именам подпапок, значения содержат полные настройки каждого метода. Без файла оцениваются M0 и M1, параметры из TIFF неизвестны. Для повторяемости отдельно сохраните версию алгоритма и настройки генерации этих файлов.

## Вызвать segment напрямую

После реализации src/segment.py участником 2 можно убрать --predictions и передать --configs. Пример структуры variants.json с предварительными числами из config.json

~~~json
{
  "M0": {"method": "M0", "invert": false, "smooth_sigma": 1.0, "background_sigma": 10.0},
  "M1": {"method": "M1", "invert": false, "smooth_sigma": 1.0, "background_sigma": 10.0}
}
~~~

~~~powershell
python evaluate.py --data data --splits splits.csv --configs variants.json --split pilot --output results/pilot_direct
python evaluate.py --data data --splits splits.csv --configs variants.json --split dev --output results/dev_direct
~~~

Время учитывает вызовы segment без чтения и записи TIFF. Оценка времени на 54 записи в pilot приблизительная. В режиме готовых TIFF поля времени остаются пустыми.

## Однократная проверка val

Выбор по среднему Dice на 54 записях dev, при равенстве приоритет у M0. Если у какого-то метода Dice не определён хотя бы для одной записи, автоматический выбор приостанавливается. До проверки сохраните код, конфигурации и run.json. Запускайте только один из двух режимов на 18 отложенных записях. Для готовых TIFF проверьте, что они получены именно с зафиксированными настройками.

~~~powershell
python evaluate.py --data data --predictions predictions --splits splits.csv --split val --fixed results/dev/run.json --output results
~~~

Для прямого вызова вместо этого используйте

~~~powershell
python evaluate.py --data data --splits splits.csv --split val --fixed results/dev_direct/run.json --output results
~~~

Сравниваются M0 и лучший вариант M1. Выбор из dev сохраняется независимо от результата val. Для каждого запуска используйте отдельную папку, существующие таблицы защищены от перезаписи.

## Таблицы

- per_frame.csv и per_record.csv содержат TP, FP, FN и метрики по кадрам и записям.
- summary.csv содержит средние метрики и количество учтённых записей для каждой, выборочное стандартное отклонение Dice и время на кадр в миллисекундах при прямом запуске.
- comparison.csv показывает победы, ничьи и поражения каждого M1 относительно M0 и среднюю разницу Dice на записях, где определены оба значения.
- examples.csv появляется при наличии ошибок. В нём указаны кадры с максимальным количеством лишних или пропущенных пикселей для визуальной проверки.
- run.json хранит разбиение, доступные параметры и выбор на dev.

Для каждой записи суммируются TP, FP и FN по всем кадрам до расчёта метрик. При нулевом знаменателе ячейка остаётся пустой. В среднем каждая запись с определённой метрикой весит одинаково. Это внутренние правила сравнения. Для контроля и реальной серии эталонных масок нет, evaluate.py к ним не применяется.
