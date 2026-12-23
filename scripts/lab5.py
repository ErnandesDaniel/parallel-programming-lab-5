#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Эксперименты ЛР №5 (GPGPU, OpenMP target offload).

Подкоманды:
  series — серия по N: время GPGPU-версии (5 повторов, медиана, 95% ДИ),
           сравнение с последовательной (lab3_noomp) и OpenMP (lab3);
           сбор времени по этапам
  plot   — графики: время/ускорение и доли этапов (нормированная диаграмма)

Запуск из корня проекта (данные ЛР3 — results/lab3_series_N.csv):
  python3 scripts/lab5.py series --threads 6 --repeats 5 --out results/series_lab5.csv
  ~/.venvs/lab1/bin/python scripts/lab5.py plot
"""

import argparse
import csv
import math
import os
import re
import statistics
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAB5 = os.path.join(ROOT, "lab5")
RES = os.path.join(ROOT, "results")

MS_RE = re.compile(r"Milliseconds passed:\s*(-?[0-9.]+)")
STAGE_RE = re.compile(
    r"stage_ms:\s*Generate=([0-9.]+)\s+Map=([0-9.]+)\s+Merge=([0-9.]+)\s+"
    r"Sort=([0-9.]+)\s+Reduce=([0-9.]+)")
STAGES = ["Generate", "Map", "Merge", "Sort", "Reduce"]
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447}

POINTS = [250, 500, 1000, 2000, 4000, 8000, 12000, 18000, 96200, 174400,
          252600, 330800, 409000, 487200, 565400, 643600, 721800, 800000]


def write_csv(path, header, rows):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_once(binary, n, threads):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    t0 = time.monotonic()
    p = subprocess.run([binary, str(n)], capture_output=True, text=True, env=env)
    wall = (time.monotonic() - t0) * 1000.0
    if p.returncode != 0:
        raise SystemExit("%s %d: код %d\n%s%s"
                         % (binary, n, p.returncode, p.stdout, p.stderr))
    m = MS_RE.search(p.stdout)
    if not m:
        raise SystemExit("не разобран вывод:\n%s" % p.stdout)
    ms = float(m.group(1))
    sm = STAGE_RE.search(p.stderr)
    stages = tuple(float(x) for x in sm.groups()) if sm else None
    ok = ms > 0 and -15.0 <= wall - ms <= 150.0
    return ms, ok, stages


def valid_once(binary, n, threads, label=""):
    while True:
        ms, ok, stages = run_once(binary, n, threads)
        if ok:
            return ms, stages
        print("  ! %s: насчитано %.3f мс — выброс/скачок часов, перезамер"
              % (label or ("N=%d" % n), ms), flush=True)


def cmd_series(a):
    base_path = os.path.join(RES, "lab3_series_N.csv")
    base = {}
    for r in read_csv(base_path):
        base[int(r["N"])] = (float(r["seq_ms"]), float(r["par_ms"]),
                             float(r["speedup"]))
    ns = POINTS
    print("Серия GPGPU (OpenMP target, threads=%d), повторов %d, точек %d"
          % (a.threads, a.repeats, len(ns)), flush=True)

    valid_once(LAB5, ns[-1], a.threads, "прогрев")
    vals = {n: [] for n in ns}
    stg = {n: [[] for _ in STAGES] for n in ns}
    for r in range(a.repeats):
        order = ns if r % 2 == 0 else list(reversed(ns))
        print("Раунд %d/%d (%s):" % (r + 1, a.repeats,
                                     "прямой" if r % 2 == 0 else "обратный"), flush=True)
        for n in order:
            ms, stages = valid_once(LAB5, n, a.threads, "N=%d" % n)
            vals[n].append(ms)
            for i in range(len(STAGES)):
                stg[n][i].append(stages[i])
            print("  N=%-8d %9.3f мс" % (n, ms), flush=True)

    rows = []
    stage_rows = []
    print("\n%-8s %9s %9s %9s %8s %8s %9s" % ("N", "seq", "OpenMP", "GPGPU",
                                              "S_omp", "S_gpg", "±95% ДИ"))
    for n in ns:
        seq_ms, omp_ms, sp_omp = base[n]
        v = vals[n]
        med = statistics.median(v)
        mean = statistics.fmean(v)
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        ci = T95.get(len(v), 1.96) * sd / math.sqrt(len(v))
        sp = seq_ms / med
        rows.append([n, seq_ms, omp_ms, round(sp_omp, 3)]
                    + [round(x, 3) for x in v]
                    + [round(med, 3), round(ci, 3), round(sp, 3)])
        smed = [statistics.median(stg[n][i]) for i in range(len(STAGES))]
        stage_rows.append([n] + [round(x, 3) for x in smed])
        print("%-8d %9.3f %9.3f %9.3f %8.3f %8.3f %9.3f"
              % (n, seq_ms, omp_ms, med, sp_omp, sp, ci))

    header = (["N", "seq_ms", "omp_ms", "speedup_omp"]
              + ["run%d" % (i + 1) for i in range(a.repeats)]
              + ["lab5_ms", "ci95_ms", "speedup_lab5"])
    write_csv(a.out, header, rows)
    print("записано: %s" % a.out)

    spath = os.path.join(RES, "stages_lab5.csv")
    write_csv(spath, ["N"] + STAGES, stage_rows)
    print("записано: %s" % spath)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def cmd_plot(a):
    plt = _mpl()
    res = a.dir
    made = []

    path = os.path.join(res, "series_lab5.csv")
    if os.path.exists(path):
        rows = read_csv(path)
        ns = [int(r["N"]) for r in rows]
        seq = [float(r["seq_ms"]) for r in rows]
        omp = [float(r["omp_ms"]) for r in rows]
        gpu = [float(r["lab5_ms"]) for r in rows]
        ci = [float(r["ci95_ms"]) for r in rows]
        s_omp = [float(r["speedup_omp"]) for r in rows]
        s_gpu = [float(r["speedup_lab5"]) for r in rows]
        lo = [s - s * c / max(t, 1e-9) for s, c, t in zip(s_gpu, ci, gpu)]
        hi = [s + s * c / max(t, 1e-9) for s, c, t in zip(s_gpu, ci, gpu)]
        err_lo = [max(0.0, s - l) for s, l in zip(s_gpu, lo)]
        err_hi = [h - s for s, h in zip(s_gpu, hi)]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
        ax1.plot(ns, seq, marker="o", color="#1f77b4", label="seq (lab3_noomp)")
        ax1.plot(ns, omp, marker="s", color="#2ca02c", label="OpenMP (lab3)")
        ax1.plot(ns, gpu, marker="^", color="#d62728", linestyle="--",
                 label="GPGPU (lab5, OpenMP target)")
        ax1.set_xscale("log")
        ax1.set_xlabel("N (лог. шкала)")
        ax1.set_ylabel("время, мс")
        ax1.set_title("Время: seq, OpenMP и GPGPU (target offload)")
        ax1.grid(alpha=0.3, which="both")
        ax1.legend()

        ax2.errorbar(ns, s_gpu, yerr=[err_lo, err_hi], marker="^", color="#d62728",
                     linestyle="--", capsize=3, label="GPGPU (lab5), 95% ДИ")
        ax2.plot(ns, s_omp, marker="s", color="#2ca02c", label="OpenMP (lab3)")
        ax2.axhline(1.0, color="#999999", linestyle=":", linewidth=1)
        ax2.set_xscale("log")
        ax2.set_xlabel("N (лог. шкала)")
        ax2.set_ylabel("ускорение S = T_seq / T_par")
        ax2.set_title("Ускорение: OpenMP против GPGPU (target на CPU)")
        ax2.grid(alpha=0.3, which="both")
        ax2.legend()
        fig.tight_layout()
        out = os.path.join(res, "compare_lab5.png")
        fig.savefig(out)
        plt.close(fig)
        made.append(out)

    path = os.path.join(res, "stages_lab5.csv")
    if os.path.exists(path):
        rows = read_csv(path)
        ns = [int(r["N"]) for r in rows]
        pos = list(range(len(ns)))
        shares = []
        for st in STAGES:
            tot = [sum(float(r[s]) for s in STAGES) for r in rows]
            shares.append([float(r[st]) / t if t > 0 else 0.0
                           for r, t in zip(rows, tot)])
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
        ax.stackplot(pos, *shares, labels=STAGES, colors=colors)
        step = 3
        ax.set_xticks(pos[::step])
        ax.set_xticklabels([str(n) for n in ns[::step]], rotation=45, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, len(ns) - 1)
        ax.set_xlabel("N")
        ax.set_ylabel("доля времени этапа (0..1)")
        ax.set_title("GPGPU (OpenMP target, 6 потоков): доли времени этапов")
        ax.grid(alpha=0.2)
        ax.legend(loc="lower center", ncol=5, fontsize=8)
        fig.tight_layout()
        out = os.path.join(res, "stage_shares_lab5.png")
        fig.savefig(out)
        plt.close(fig)
        made.append(out)

    for o in made:
        print("записано: %s" % o)


def main():
    p = argparse.ArgumentParser(description="Эксперименты ЛР №5 (GPGPU)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("series", help="серия по N с 95% ДИ и этапами")
    s.add_argument("--threads", type=int, default=6)
    s.add_argument("--repeats", type=int, default=5)
    s.add_argument("--out", default=os.path.join(RES, "series_lab5.csv"))
    s.set_defaults(func=cmd_series)

    pl = sub.add_parser("plot", help="графики")
    pl.add_argument("--dir", default=RES)
    pl.set_defaults(func=cmd_plot)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
