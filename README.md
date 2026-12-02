# SynthRel: Генератор синтетических реляционных данных для стресс-тестирования СУБД

> **Тема ВКР:** Разработка генератора синтетических реляционных данных для стресс-тестирования СУБД с сохранением ссылочной целостности и временных зависимостей.

---

## 📌 О проекте

Инструмент решает ключевые проблемы синтетической генерации данных для нагрузочного и стресс-тестирования современных реляционных СУБД (PostgreSQL и др.):
1. **Сохранение ссылочной целостности (Referential Integrity):** построение ориентированного графа схемы (DAG), топологическая сортировка, строгая проверка `unique_parent`, кардинальность `cardinality_range` (1:N), статусная фильтрация (`filter_parent`) и закон Ципфа/Парето.
2. **Сохранение причинно-следственных временных связей (Temporal Integrity):** поддержка всех отношений (`greater_or_equal`, `greater`, `less_or_equal`, `less`), внутристрочная топология колонок, неоднородный пуассоновский поток (`poisson_timeline`) с суточным профилем и A/B-режим `shuffle_dates`.
3. **Высокая производительность и потоковая загрузка:** векторизованная генерация на NumPy, чанковая (batch) обработка с освобождением неиспользуемого контекста, пакетная запись CSV и прямой стриминг в PostgreSQL через `COPY FROM STDIN`.

---

## 🗂 Структура проекта

```text
├── configs/
│   └── ecommerce_rules.yaml      # Декларативное описание правил генерации и связей
├── schemas/
│   └── ecommerce_schema.sql      # DDL тестовой базы данных E-Commerce (PostgreSQL)
├── src/
│   └── synthrel/
│       ├── core/
│       │   ├── models.py         # Pydantic-модели и строгая валидация ссылок/типов
│       │   ├── graph.py          # Граф зависимостей (DAG, топологическая сортировка таблиц и колонок)
│       │   └── temporal.py       # Движок временных зависимостей, Poisson timeline, shuffle_dates
│       ├── generators/
│       │   ├── distributions.py  # Векторизованные распределения (Zipf, Cardinality, Exp, Normal)
│       │   └── table_generator.py# Чанковый генератор таблиц и двухфазных агрегатов сумм
│       ├── loaders/
│       │   ├── csv_exporter.py   # Пакетный CSV-экспортер
│       │   └── pg_loader.py      # Загрузчик и прямой стример в PostgreSQL (COPY FROM STDIN)
│       ├── validation.py         # Валидатор сгенерированных CSV (отчет report/validation.md)
│       ├── benchmark.py          # Бенчмарк-харнесс (10^4 - 10^7 строк, results.md / results.json)
│       └── cli.py                # Консольный интерфейс Typer
├── tests/
│   ├── test_graph.py             # Тесты графа, валидации конфига, отношений времени и Пуассона
│   └── test_generator.py         # Интеграционные тесты генерации, 1:N/1:1 FK и shuffle_dates
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🚀 Быстрый старт

### 1. Активация виртуального окружения
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Валидация конфигурации и расчет порядка генерации
```powershell
synthrel validate configs/ecommerce_rules.yaml
```

### 3. Генерация синтетического датасета в CSV (с масштабом и чанками)
```powershell
synthrel generate configs/ecommerce_rules.yaml --output-dir ./output --scale 1.0 --batch-size 50000
```

### 4. Проверка целостности сгенерированных данных (PK, UNIQUE, FK, время, суммы)
```powershell
synthrel verify-data configs/ecommerce_rules.yaml --data-dir ./output
```

### 5. Загрузка в PostgreSQL через COPY (из CSV или прямым стримингом)
```powershell
# Из готовых CSV:
synthrel load-pg --dbname postgres --user postgres

# Или прямой стриминг батчей в PostgreSQL без промежуточных CSV:
synthrel generate configs/ecommerce_rules.yaml --stream-to-pg --dbname postgres --user postgres
```

### 6. Запуск бенчмарков (10^4, 10^5, 10^6 строк)
```powershell
synthrel bench configs/ecommerce_rules.yaml --presets 10k,100k,1m --repeats 3
```

### 7. Запуск модульных тестов
```powershell
pytest -v
```
