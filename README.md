# Лабораторная работа 4. Ансамблевая классификация

## Файлы

- ensemble.py — классификация случайным лесом и параметры запуска.
- data.py — чтение CSV, разбиение и метрики.
- tree.py — код одиночного дерева и преобразования признаков из работы 3.
- experiments.py — эксперимент с 50–100 деревьями и графики.
- verify_baseline.py — повторная проверка результатов одиночных деревьев.
- lab3_metrics.csv — результаты лабораторной 3.
- census_income.csv, adult.names — данные и описание UCI.
- results/ — метрики, график и параметры эксперимента.
- report.py, Отчёт 4.pdf — создание и готовая версия отчёта.

## Запуск

Python 3.10 или новее. Из папки работы:

    python -m pip install -r requirements.txt
    python ensemble.py --technique random_forest --members 80
    python experiments.py
    python verify_baseline.py
    python -m unittest test_ensemble.py
    python report.py

Параметры леса: --members, --max-depth, --min-leaf, --max-features. Для данных можно указать --data путь_к_CSV. По умолчанию используется Census Income. Параметры разбиения: --train-share и --seed.

Для report.py нужны шрифты Times New Roman из C:/Windows/Fonts.

Источник данных: https://archive.ics.uci.edu/dataset/2/adult
