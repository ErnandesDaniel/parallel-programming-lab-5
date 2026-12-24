# Лабораторная работа №5 — «Высокопроизводительные вычисления»

Изучение технологий GPGPU.

Та же задача и вариант, что в ЛР №1–4; этапы Map (M1, M2), Merge, Sort и Reduce
вынесены в target-регионы OpenMP (OpenMP target offload — технология GPGPU,
допускается методичкой). Generate остаётся на CPU.

## Вариант

`A = 768`, `A mod 47 = 16`: Map M1 = `|tanh(x) − 1|` (V=3),
Map M2 = `|sin(M2[i]+M2[i-1])|` (V=1), Merge = `min(M1, M2)` (V=5),
Sort = сортировка вставками (V=5), Reduce = сумма `sin` по чётным
`(int)(M2[i]/min)`. Диапазоны Generate: `M1` — `[0.01, 3]`,
`M2` — `[A, 10·A] = [768, 7680]`. Поправки против вырождения (диапазон M1 и
модуль в Map M1) — см. README ЛР1.

## Что сделано (GPGPU: OpenMP target offload)

| Этап | Реализация в `lab5.c` |
|---|---|
| Generate | CPU: тот же поток `rand_r`, что в ЛР1, блоками через `rand_advance` (skip-ahead) — не зависит от потоков и совпадает с ЛР1/ЛР3 |
| Map M1 | `#pragma omp target teams distribute parallel for map(tofrom: m1[0:n])` |
| Map M2 | копия `M2` на CPU, затем `target teams distribute parallel for map(to: copy) map(from: m2)` |
| Merge | `target teams distribute parallel for map(to: m1) map(tofrom: m2)` |
| Sort | `target teams distribute parallel for` по 2 половинам (вызов `insertion_sort` помечен `declare target`), затем слияние половин |
| Reduce | два `target`-цикла: `reduction(min:mn)` и `reduction(+:x)` |

`declare target` — для `insertion_sort`, вызываемой из target-региона.

**Среда:** в используемой WSL2 нет доступных устройств/рантаймов GPGPU
(OpenCL/CUDA/HIP не установлены), поэтому gcc исполняет target-регионы по
host fallback — на CPU (методичка допускает вычисления на CPU). При наличии
GPU-устройства и плагина offload этот же код исполняет target-регионы на
устройстве. В `stderr` печатается время по этапам (`stage_ms: …`).

## Сборка и запуск

```sh
make                                  # gcc -O3 -Wall -Werror -fopenmp -o lab5 lab5.c -lm

OMP_NUM_THREADS=6 ./lab5 N            # 100 экспериментов
./lab5 N verify                       # 5 экспериментов, X совпадает с lab3/lab4/lab1
```

## Эксперименты

```sh
python3 scripts/lab5.py series --threads 6 --repeats 5 --out results/series_lab5.csv
~/.venvs/lab1/bin/python scripts/lab5.py plot
```

Базовые значения `seq`/`OpenMP` берутся из `results/lab3_series_N.csv` (данные
ЛР3). Скрипт сохраняет `series_lab5.csv` (медиана, 95% ДИ, ускорение) и
`stages_lab5.csv` (время по этапам); графики — `compare_lab5.png`,
`stage_shares_lab5.png`.

## Структура проекта

```
lab5.c              — программа (OpenMP target offload)
Makefile            — сборка
scripts/lab5.py     — серия по N с 95% ДИ, этапы, графики
results/            — series_lab5.csv, stages_lab5.csv, lab3_series_N.csv, PNG
docs/report.md      — черновик отчёта
docs/demo.md        — сценарий демонстрации
```

## Отчёт

Постановка, реализация этапов на target, время/ускорение, доли этапов,
накладные расходы, доверительный интервал, выводы — в `docs/report.md`.
