# Лабораторные работы по дисциплине "Прикладные системы и фреймворки искусственного интеллекта"

Фокин Леонид Александрович, М8О-401Б-23.

[Логистическая и линейная регрессия](lab2.ipynb)

## Как запустить

Для запуска из терминала выполните команды из корня репозитория в этой ветке (проверено на Python 3.12). Если открываете ноутбук в Jupyter или VS Code, выберите ядро из `.venv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_models.py
jupyter execute --timeout=600 lab2.ipynb
```

Датасеты уже в репозитории: [источники и подготовка](data/README.md).
