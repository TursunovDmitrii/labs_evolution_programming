"""Лабораторная работа № 2: раскраска графа — серии запусков и графики.

Примеры:
    python run.py single --seed 2026            # один запуск
    python run.py series --runs 30              # серия + results/*.csv + figures/*.png

Алгоритм находится в ga.py; здесь постановка экспериментов, примеры решений
и визуализация.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ga import (ColoringConfig, ColoringGA, Graph, clique_size, colors_used,
                conflicts_of, dsatur, dsatur_baseline, generate_random, is_proper,
                random_greedy_baseline, random_search)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "data")
INSTANCE = os.path.join(DATA, "graph_n40_p040_s1.json")

SEED0, DEFAULT_RUNS, DEFAULT_BUDGET = 2026, 30, 60_000
TRACE_POINTS = 150

BASE = dict(
    pop_size=100,
    k_max=8,
    lam=20.0,
    selection="tournament",
    tournament_size=3,
    crossover="ux",
    crossover_prob=0.9,
    mutation="targeted",
    mutation_prob=0.25,
    mutation_events=4,
    repair=True,
    repair_passes=3,
    elite_count=2,
)

GROUPS = {
    "baseline": {},
    "penalty": {"repair": False},
    "penalty_weak": {"repair": False, "lam": 2.0},
    "cx_gpx": {"crossover": "gpx"},
    "mut_reset": {"mutation": "reset"},
    "rep_k10": {"k_max": 10},
}

TITLES = {
    "baseline": "Базовая: ремонт, UX, направленная мутация, K=8",
    "penalty": "Только штраф (lam=20), без ремонта",
    "penalty_weak": "Слабый штраф (lam=2), без ремонта",
    "cx_gpx": "Кроссинговер GPX вместо UX",
    "mut_reset": "Случайная мутация вместо направленной",
    "rep_k10": "Ремонт, но K_MAX=10",
}

SHORT = {"baseline": "ремонт+UX", "penalty": "штраф λ=20", "penalty_weak": "штраф λ=2",
         "cx_gpx": "GPX", "mut_reset": "случайная мутация", "rep_k10": "K_MAX=10"}
COLORS = {"baseline": "C0", "penalty": "C3", "penalty_weak": "C4",
          "cx_gpx": "C1", "mut_reset": "C2", "rep_k10": "C5"}

PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
           "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})


# --------------------------------------------------------------------------
# Инстанс и эксперименты
# --------------------------------------------------------------------------
def ensure_instance() -> Graph:
    os.makedirs(DATA, exist_ok=True)
    if not os.path.exists(INSTANCE):
        generate_random(n=40, p=0.4, seed=1).save(INSTANCE)
    return Graph.load(INSTANCE)


def build_config(group: str, budget: int, seed: int = 0) -> ColoringConfig:
    params = dict(BASE)
    params.update(GROUPS[group])
    return ColoringConfig(fe_budget=budget, seed=seed, **params)


def trace_on_grid(hist_fe, hist, grid):
    out = np.full(grid.shape, np.nan)
    finite = np.isfinite(hist)
    if not finite.any():
        return out
    first = int(np.argmax(finite))
    mask = grid >= hist_fe[first]
    out[mask] = np.interp(grid[mask], hist_fe[finite], hist[finite])
    return out


def run_group(group: str, runs: int, budget: int, graph: Graph, opt: int) -> dict:
    cfg = build_config(group, budget)
    grid = np.linspace(BASE["pop_size"], budget, TRACE_POINTS)

    results, colors, fits = [], [], []
    for i in range(runs):
        res = ColoringGA(graph, dataclasses.replace(cfg, seed=SEED0 + i)).run()
        results.append(res)
        colors.append(trace_on_grid(res.hist_fe, res.hist_colors, grid))
        fits.append(trace_on_grid(res.hist_fe, res.hist_best_fit, grid))
        print(f"  [{group}] run {i + 1:2d}/{runs} seed={res.seed} "
              f"colors={res.best_colors} t={res.time_sec:.2f}s", flush=True)

    found = [r.best_colors for r in results if r.best_colors is not None]
    feas_rate = len(found) / len(results)
    fe_opt = []
    for r in results:
        idx = np.nonzero(r.hist_colors <= opt)[0]
        fe_opt.append(r.hist_fe[idx[0]] if idx.size else np.inf)

    rows = [{
        "group": group, "seed": r.seed, "best_colors": r.best_colors,
        "best_fitness": r.best_fitness, "feasible": int(r.feasible_found),
        "fe": r.fe, "generations": r.generations, "time_sec": r.time_sec,
        "k_max": cfg.k_max, "lam": cfg.lam, "crossover": cfg.crossover,
        "mutation": cfg.mutation, "repair": int(cfg.repair),
    } for r in results]

    summary = {
        "group": group, "title": TITLES[group], "n": len(results),
        "feasible_rate": feas_rate,
        "best_colors": int(min(found)) if found else None,
        "mean_colors": float(np.mean(found)) if found else None,
        "median_colors": float(np.median(found)) if found else None,
        "std_colors": float(np.std(found, ddof=1)) if len(found) > 1 else None,
        "worst_colors": int(max(found)) if found else None,
        "opt_hit_rate": float(np.mean([r.best_colors == opt for r in results])),
        "fe_to_opt_median": (float(np.median([v for v in fe_opt if np.isfinite(v)]))
                             if np.isfinite(fe_opt).any() else None),
        "time_mean": float(np.mean([r.time_sec for r in results])),
    }
    good = [r for r in results if r.best_colors is not None]
    best_run = min(good, key=lambda r: r.best_colors) if good else None
    return {"summary": summary, "rows": rows, "grid": grid,
            "colors": np.vstack(colors), "fits": np.vstack(fits),
            "best_solution": best_run.best_solution if best_run else [],
            "final": np.array([np.inf if c is None else c for c in
                               (r.best_colors for r in results)])}


def run_baselines(runs: int, budget: int, graph: Graph) -> dict:
    ds = dsatur_baseline(graph)
    greedy = [random_greedy_baseline(graph, restarts=2000, seed=SEED0 + i)
              for i in range(runs)]
    searches = [random_search(graph, budget, SEED0 + i, build_config("baseline", budget))
                for i in range(runs)]
    found = [r["best_colors"] for r in searches if r["best_colors"] is not None]
    return {
        "dsatur": {"colors": ds.best_colors, "time": ds.time_sec},
        "greedy": {"values": [g[0] for g in greedy],
                   "times": [g[2] for g in greedy],
                   "time_mean": float(np.mean([g[2] for g in greedy]))},
        "random": {"values": [r["best_colors"] for r in searches],
                   "feasible_rate": len(found) / len(searches),
                   "time_mean": float(np.mean([r["time_sec"] for r in searches]))},
    }


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if not np.isfinite(value):
            return ""
        if value == int(value) and abs(value) < 1e6:
            return str(int(value))
        return f"{value:.4f}"
    return value


def write_csv(rows, summaries, opt: int, baselines: dict) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for row in rows:
            wr.writerow({k: fmt(v) for k, v in row.items()})

    fields = ["group", "title", "n", "feasible_rate", "best_colors", "mean_colors",
              "median_colors", "std_colors", "worst_colors", "opt_hit_rate",
              "fe_to_opt_median", "time_mean"]
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval="")
        wr.writeheader()
        for s in summaries:
            wr.writerow({k: fmt(v) for k, v in s.items()})

    with open(os.path.join(RESULTS, "baselines.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["method", "run", "colors", "time_sec"])
        wr.writerow(["DSatur", 0, baselines["dsatur"]["colors"],
                     f"{baselines['dsatur']['time']:.4f}"])
        for i, (k, dt) in enumerate(zip(baselines["greedy"]["values"],
                                        baselines["greedy"]["times"])):
            wr.writerow(["random_greedy(2000)", i, k, f"{dt:.4f}"])
        for i, r in enumerate(baselines["random"]["values"]):
            wr.writerow(["random_search", i, "" if r is None else r,
                         f"{baselines['random']['time_mean']:.3f}"])


def write_examples(graph: Graph, data: dict) -> None:
    """Два допустимых и три недопустимых решения — для отчёта."""
    best = np.array(data["baseline"]["best_solution"])
    ref = dsatur(graph)
    bad1 = best.copy()
    bad1[0] = int(best[graph.adj[0][0]])
    bad2 = best.copy()
    c1, c2 = int(np.unique(best)[0]), int(np.unique(best)[1])
    bad2[best == c2] = c1
    rng = np.random.default_rng(1616)
    bad3 = rng.integers(1, 8, size=graph.n)

    def classes(colors):
        out = {}
        for v, c in enumerate(colors, start=1):
            out.setdefault(str(int(c)), []).append(v - 1)
        return {k: out[k] for k in sorted(out, key=int)}

    payload = {
        "feasible_1": {"source": "ГА (лучшее)", "colors": int(colors_used(best)),
                       "conflicts": conflicts_of(graph, best), "vector": [int(c) for c in best],
                       "classes": classes(best)},
        "feasible_2": {"source": "DSatur", "colors": int(colors_used(ref)),
                       "conflicts": conflicts_of(graph, ref), "vector": [int(c) for c in ref],
                       "classes": classes(ref)},
        "infeasible_1": {"source": "лучшее решение с одной перекрашенной вершиной",
                         "colors": int(colors_used(bad1)), "conflicts": conflicts_of(graph, bad1),
                         "vector": [int(c) for c in bad1]},
        "infeasible_2": {"source": "слияние двух классов (6 цветов)",
                         "colors": int(colors_used(bad2)), "conflicts": conflicts_of(graph, bad2),
                         "vector": [int(c) for c in bad2]},
        "infeasible_3": {"source": "случайная раскраска",
                         "colors": int(colors_used(bad3)), "conflicts": conflicts_of(graph, bad3),
                         "vector": [int(c) for c in bad3]},
    }
    with open(os.path.join(RESULTS, "examples.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    for key, ex in payload.items():
        print(f"  {key}: цветов {ex['colors']}, конфликтов {ex['conflicts']}, "
              f"допустимо={is_proper(graph, np.array(ex['vector']))}")


# --------------------------------------------------------------------------
# Графики
# --------------------------------------------------------------------------
def fig_convergence(data, path):
    grid, colors = data["baseline"]["grid"], data["baseline"]["colors"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    for row in colors:
        ax1.step(grid, row, where="post", color="C0", alpha=0.18, lw=0.7)
    ax1.step(grid, np.nanmedian(colors, axis=0), where="post", color="C0", lw=2.2,
             label="медиана по 30 запускам")
    ax1.axhline(7, color="C3", ls="--", lw=1.0, label="оптимум χ = 7 (клика)")
    ax1.set_xlabel("Число обращений к фитнес-функции (FE)")
    ax1.set_ylabel("Лучшее число цветов (допустимые решения)")
    ax1.set_title("Сходимость ГА: 30 запусков, базовая конфигурация")
    ax1.set_ylim(2.5, 11)
    ax1.legend(fontsize=8)

    reach = np.array([np.mean(np.nan_to_num(colors[:, j], nan=99.0) <= 7)
                      for j in range(colors.shape[1])])
    ax2.plot(grid, 100 * reach, color="C0", lw=1.8)
    ax2.set_xlabel("FE")
    ax2.set_ylabel("Доля запусков с 7 цветами, %")
    ax2.set_title("Выход на оптимум χ = 7")
    ax2.set_ylim(0, 105)
    ax2.text(0.02, 0.06, f"допустимые решения найдены в "
                         f"{100 * np.isfinite(colors).any(axis=1).mean():.0f} % запусков",
             transform=ax2.transAxes, fontsize=8, color="#444444")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_groups(data, path):
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for group in GROUPS:
        grid, colors = data[group]["grid"], data[group]["colors"]
        ax.step(grid, np.nanmedian(colors, axis=0), where="post", lw=1.8,
                color=COLORS[group], label=SHORT[group])
    ax.set_xlabel("FE")
    ax.set_ylabel("Медиана лучшего числа цветов")
    ax.set_title("Сравнение конфигураций по числу цветов (допустимые решения)")
    ax.set_ylim(4, 10.5)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_bars(summaries, path):
    s = {x["group"]: x for x in summaries}
    x = np.arange(len(GROUPS))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    best = [s[g]["best_colors"] or 0 for g in GROUPS]
    med = [s[g]["median_colors"] or 0 for g in GROUPS]
    w = 0.38
    ax1.bar(x - w / 2, best, w, label="лучшее", color="C0")
    ax1.bar(x + w / 2, med, w, label="медиана", color="C1")
    ax1.axhline(7, color="C3", ls="--", lw=1.0, label="оптимум χ = 7")
    ax1.set_xticks(x, [SHORT[g] for g in GROUPS], rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("Число цветов")
    ax1.set_title("Качество раскрасок")
    ax1.set_ylim(0, 12)
    ax1.legend(fontsize=8, ncol=3, loc="upper center")

    rates = [100 * s[g]["opt_hit_rate"] for g in GROUPS]
    ax2.bar(x, rates, color=[COLORS[g] for g in GROUPS])
    ax2.set_xticks(x, [SHORT[g] for g in GROUPS], rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Доля запусков, нашедших 7 цветов, %")
    ax2.set_title("Попадание в оптимум χ = 7")
    ax2.set_ylim(0, 105)
    for xi, r in zip(x, rates):
        ax2.text(xi, r + 2, f"{r:.0f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_fe_to_opt(data, path):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    values, labels = [], []
    for group in GROUPS:
        grid, colors = data[group]["grid"], data[group]["colors"]
        vals = []
        for row in colors:
            idx = np.nonzero(row <= 7)[0]
            vals.append(grid[idx[0]] if idx.size else np.nan)
        vals = np.array(vals, dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            continue
        values.append(finite)
        labels.append(f"{SHORT[group]}\n({finite.size}/{vals.size})")
    if not values:
        plt.close(fig)
        return
    bp = ax.boxplot(values, tick_labels=labels, patch_artist=True, showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("C0")
        patch.set_alpha(0.35)
    ax.set_ylabel("FE до первого решения с 7 цветами")
    ax.set_title("Скорость выхода на оптимум (в скобках — успешные запуски)")
    ax.tick_params(axis="x", labelsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_baselines(summaries, baselines, opt, path):
    base = [x for x in summaries if x["group"] == "baseline"][0]
    greedy = np.array([v for v in baselines["greedy"]["values"]], dtype=float)
    random_vals = [v for v in baselines["random"]["values"] if v is not None]
    names = ["DSatur", "случайный\nжадный", "случайный\nпоиск", "ГА\n(базовая)"]
    best = [baselines["dsatur"]["colors"], int(greedy.min()),
            min(random_vals) if random_vals else 0, base["best_colors"] or 0]
    mean = [baselines["dsatur"]["colors"], float(greedy.mean()),
            float(np.mean(random_vals)) if random_vals else 0.0, base["mean_colors"] or 0.0]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.bar(x - w / 2, best, w, label="лучшее", color="C0")
    ax.bar(x + w / 2, mean, w, label="среднее", color="C1")
    ax.axhline(opt, color="C3", ls="--", lw=1.0, label=f"χ = {opt}")
    for xi, v in zip(x, mean):
        if v == 0:
            ax.text(xi, 0.25, "нет доп.\nрешений", ha="center", fontsize=7, color="C3")
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("Число цветов")
    ax.set_title("Сравнение с конструктивными эвристиками и случайным поиском")
    ax.set_ylim(0, 11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_solution(graph, data, path):
    colors = np.array(data["baseline"]["best_solution"])
    n = graph.n
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.column_stack([np.cos(angles), np.sin(angles)])
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    for i, j in graph.edges:
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                color="#bbbbbb", lw=0.6, zorder=1, alpha=0.7)
    for v in range(n):
        ax.scatter(pos[v, 0], pos[v, 1], s=330,
                   color=PALETTE[(int(colors[v]) - 1) % len(PALETTE)],
                   edgecolors="black", linewidths=0.7, zorder=2)
        ax.text(pos[v, 0], pos[v, 1], str(v), ha="center", va="center",
                fontsize=7, color="white", zorder=3)
    ax.set_title(f"Лучшая найденная раскраска ({colors_used(colors)} цветов)\n"
                 f"цветов: {colors_used(colors)}, конфликтов: {conflicts_of(graph, colors)}")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_flowchart(path):
    fig, ax = plt.subplots(figsize=(7.4, 9.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 21)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f1fb", ec="C0", fs=9):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.25",
                                    linewidth=1.2, edgecolor=ec, facecolor=fc))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs)

    def diamond(x, y, w, h, text):
        ax.add_patch(plt.Polygon([[x, y + h / 2], [x + w / 2, y], [x, y - h / 2],
                                  [x - w / 2, y]], closed=True, facecolor="#fdf2d0",
                                 edgecolor="C1", linewidth=1.2))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=12, linewidth=1.1, color="#333333"))

    box(5, 20.0, 6.4, 1.3, "Старт: граф G(n=40, m=323),\nK_MAX = 8, lam = 20")
    box(5, 18.0, 6.4, 1.3, "Инициализация: случайные цвета\n1..K_MAX для каждой вершины")
    box(5, 16.0, 6.4, 1.1, "Оценка: F = |used| + lam · conflicts")
    diamond(5, 13.9, 5.4, 1.6, "FE >= бюджета?")
    box(9.6, 11.7, 2.4, 1.2, "Стоп:\nлучшая раскраска", fc="#d9f0df", ec="C2", fs=8)
    box(5, 11.6, 6.4, 1.4, "Селекция (турнир k=3)\nи кроссинговер UX / GPX")
    box(5, 9.6, 6.4, 1.4, "Мутация: направленная /\nслучайная / удаление цвета")
    box(5, 7.6, 6.4, 1.4, "Ремонт конфликтов\n(жадная перекраска, 3 прохода)")
    box(5, 5.6, 6.4, 1.2, "Оценка потомков, FE += N")
    box(5, 3.5, 6.4, 1.4, "Элитизм: 2 лучшие особи\nпереходят в новое поколение")
    box(5, 1.5, 6.4, 1.2, "Проверка допустимости\n(conflicts = 0)")

    arrow(5, 19.35, 5, 18.65)
    arrow(5, 17.35, 5, 16.55)
    arrow(5, 15.45, 5, 14.7)
    arrow(7.7, 13.9, 9.4, 12.3)
    ax.text(8.6, 14.2, "да", fontsize=8, ha="center")
    arrow(5, 13.1, 5, 12.3)
    ax.text(5.42, 12.7, "нет", fontsize=8)
    arrow(5, 10.9, 5, 10.3)
    arrow(5, 8.9, 5, 8.3)
    arrow(5, 6.9, 5, 6.2)
    arrow(5, 5.0, 5, 4.2)
    arrow(5, 2.8, 5, 2.1)
    ax.plot([1.8, 0.8, 0.8], [1.5, 1.5, 13.9], color="#333333", lw=1.1)
    ax.add_patch(FancyArrowPatch((0.8, 13.9), (2.3, 13.9), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.1, color="#333333"))
    ax.text(0.45, 7.8, "следующее\nпоколение", fontsize=7.5, rotation=90,
            va="center", ha="center")
    ax.set_title("Блок-схема ГА для раскраски графа (лабораторная работа № 2)",
                 fontsize=11, pad=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(graph, data, summaries, baselines, opt) -> None:
    os.makedirs(FIGURES, exist_ok=True)
    fig_convergence(data, os.path.join(FIGURES, "fig1_convergence.png"))
    fig_flowchart(os.path.join(FIGURES, "fig2_flowchart.png"))
    fig_groups(data, os.path.join(FIGURES, "fig3_groups.png"))
    fig_bars(summaries, os.path.join(FIGURES, "fig4_bars.png"))
    fig_fe_to_opt(data, os.path.join(FIGURES, "fig5_fe_to_opt.png"))
    fig_baselines(summaries, baselines, opt, os.path.join(FIGURES, "fig6_baselines.png"))
    fig_solution(graph, data, os.path.join(FIGURES, "fig7_solution.png"))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def cmd_series(args) -> None:
    graph = ensure_instance()
    opt = clique_size(graph)
    print(f"Инстанс: n={graph.n}, m={graph.m}, DSatur={colors_used(dsatur(graph))}, "
          f"клика={opt}", flush=True)

    t0 = time.perf_counter()
    rows, summaries, data = [], [], {}
    for group in GROUPS:
        print(f"=== {group}: {TITLES[group]} ===", flush=True)
        res = run_group(group, args.runs, args.budget, graph, opt)
        rows.extend(res["rows"])
        summaries.append(res["summary"])
        data[group] = res
    print("=== базовые методы ===", flush=True)
    baselines = run_baselines(args.runs, args.budget, graph)

    write_csv(rows, summaries, opt, baselines)
    print("=== примеры решений ===")
    write_examples(graph, data)
    if not args.no_figures:
        make_figures(graph, data, summaries, baselines, opt)

    print("\nИтог:")
    for s in summaries:
        print(f"  {s['group']:13s} допустимых {100 * s['feasible_rate']:3.0f}%  "
              f"цветов {s['best_colors']}  в оптимум {100 * s['opt_hit_rate']:3.0f}%")
    print(f"готово за {time.perf_counter() - t0:.1f} c; результаты в {RESULTS}")


def cmd_single(args) -> None:
    graph = ensure_instance()
    params = dict(BASE)
    params.update({k: v for k, v in {
        "pop_size": args.pop, "k_max": args.k_max, "lam": args.lam,
        "crossover": args.crossover, "mutation": args.mutation,
        "mutation_prob": args.mutation_prob, "repair": not args.no_repair}.items()
        if v is not None})
    res = ColoringGA(graph, ColoringConfig(fe_budget=args.budget, seed=args.seed,
                                           **params)).run()

    print(f"Граф: n={graph.n}, m={graph.m}; K_MAX={params['k_max']}, lam={params['lam']}")
    print(f"seed={res.seed}  FE={res.fe}  поколений={res.generations}  "
          f"время={res.time_sec:.2f} c")
    print(f"DSatur (эталон): {colors_used(dsatur(graph))} цветов")
    if res.best_colors is None:
        print("допустимое решение не найдено")
        return
    col = np.array(res.best_solution)
    print(f"лучшее решение: {res.best_colors} цветов, конфликтов {conflicts_of(graph, col)}, "
          f"проверка допустимости: {is_proper(graph, col)}")
    classes = {}
    for v, c in enumerate(col, start=1):
        classes.setdefault(int(c), []).append(v - 1)
    for c in sorted(classes):
        print(f"  цвет {c}: {len(classes[c]):2d} вершин {classes[c]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Лабораторная работа № 2")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("series", help="серия запусков, CSV и графики")
    s.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    s.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    s.add_argument("--no-figures", action="store_true")
    s.set_defaults(func=cmd_series)

    o = sub.add_parser("single", help="один запуск")
    o.add_argument("--seed", type=int, default=SEED0)
    o.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    o.add_argument("--pop", type=int, default=100)
    o.add_argument("--k-max", type=int, default=8)
    o.add_argument("--lam", type=float, default=20.0)
    o.add_argument("--crossover", default="ux", choices=["ux", "gpx"])
    o.add_argument("--mutation", default="targeted", choices=["targeted", "reset", "class"])
    o.add_argument("--mutation-prob", type=float, default=0.25)
    o.add_argument("--no-repair", action="store_true")
    o.set_defaults(func=cmd_single)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
