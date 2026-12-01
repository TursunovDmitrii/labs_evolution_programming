"""Лабораторная работа № 1: серии запусков ГА и графики.

Примеры:
    python run.py single --seed 2026            # один запуск, печать результата
    python run.py series --runs 30              # вся серия + results/*.csv + figures/*.png

Алгоритм находится в ga.py; здесь только постановка экспериментов и печать.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ga import (GAConfig, GeneticAlgorithm, local_random_search, make_function,
                random_search)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")

VARIANT, DIM = 16, 9
SEED0, DEFAULT_RUNS, DEFAULT_BUDGET = 2026, 30, 100_000
TRACE_POINTS = 200
THRESHOLDS = ((1e-2, "1e-2"), (1e-4, "1e-4"), (1e-6, "1e-6"), (1e-8, "1e-8"), (1e-10, "1e-10"))

BASE = dict(
    pop_size=100,
    selection="tournament",
    tournament_size=3,
    crossover="sbx",
    crossover_prob=0.9,
    sbx_eta=15.0,
    mutation_prob=0.15,
    sigma_mode="per_gene",
    elite_count=2,
    bounds_mode="clip",
)

# одна конфигурация меняет ровно один фактор относительно базовой
GROUPS = {
    "baseline": {},
    "pop_40": {"pop_size": 40},
    "pop_200": {"pop_size": 200},
    "pm_0.05": {"mutation_prob": 0.05},
    "pm_0.30": {"mutation_prob": 0.30},
    "sel_rank": {"selection": "rank"},
    "sel_roulette": {"selection": "roulette"},
    "cx_blx": {"crossover": "blx"},
    "cx_arith": {"crossover": "arithmetic"},
    "sigma_global": {"sigma_mode": "adaptive"},
    "sigma_fixed": {"sigma_mode": "fixed"},
    "bounds_reflect": {"bounds_mode": "reflect"},
}

TITLES = {
    "baseline": "Базовая (покоординатная адаптация, pop=100, pm=0.15)",
    "pop_40": "Размер популяции 40",
    "pop_200": "Размер популяции 200",
    "pm_0.05": "Вероятность мутации гена 0.05",
    "pm_0.30": "Вероятность мутации гена 0.30",
    "sel_rank": "Ранговая селекция",
    "sel_roulette": "Рулеточная селекция",
    "cx_blx": "Кроссинговер BLX-alpha",
    "cx_arith": "Арифметический кроссинговер",
    "sigma_global": "Глобальная адаптация масштаба (1/5)",
    "sigma_fixed": "Фиксированный масштаб мутации",
    "bounds_reflect": "Отражение на границах",
}

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})


# --------------------------------------------------------------------------
# Эксперименты
# --------------------------------------------------------------------------
def build_config(group: str, budget: int, seed: int = 0) -> GAConfig:
    params = dict(BASE)
    params.update(GROUPS[group])
    return GAConfig(fe_budget=budget, seed=seed, **params)


def fe_to_threshold(res, thr: float) -> float:
    idx = np.nonzero(res.hist_best <= thr)[0]
    return float(res.hist_fe[idx[0]]) if idx.size else float("inf")


def describe(values) -> dict:
    v = np.asarray(list(values), dtype=float)
    return {"n": int(v.size), "best": float(v.min()), "mean": float(v.mean()),
            "median": float(np.median(v)), "std": float(v.std(ddof=1)),
            "worst": float(v.max())}


def run_group(group: str, runs: int, budget: int, func) -> dict:
    cfg = build_config(group, budget)
    pop = cfg.pop_size
    grid = np.linspace(pop, budget, TRACE_POINTS)

    results, traces = [], []
    for i in range(runs):
        res = GeneticAlgorithm(func, func.lower, func.upper,
                               dataclasses.replace(cfg, seed=SEED0 + i)).run()
        results.append(res)
        traces.append(np.interp(grid, res.hist_fe, res.hist_best,
                                left=res.hist_best[0], right=res.hist_best[-1]))
        print(f"  [{group}] run {i + 1:2d}/{runs} seed={res.seed} "
              f"best={res.best_f:.6e} t={res.time_sec:.2f}s", flush=True)

    rows = []
    for res in results:
        rows.append({
            "group": group, "seed": res.seed, "best_f": res.best_f, "fe": res.fe,
            "generations": res.generations, "time_sec": res.time_sec,
            **{k: getattr(cfg, k) for k in ("pop_size", "selection", "crossover",
                                            "mutation_prob", "sigma_mode",
                                            "elite_count", "bounds_mode")},
            **{f"fe_to_{lab}": fe_to_threshold(res, thr) for thr, lab in THRESHOLDS},
        })

    summary = {"group": group, "title": TITLES[group], **describe([r.best_f for r in results]),
               "generations_mean": float(np.mean([r.generations for r in results])),
               "time_mean": float(np.mean([r.time_sec for r in results]))}
    for thr, lab in THRESHOLDS:
        vals = np.array([fe_to_threshold(r, thr) for r in results], dtype=float)
        finite = np.isfinite(vals)
        summary[f"fe_to_{lab}"] = float(np.median(vals[finite])) if finite.any() else None
        summary[f"sr_{lab}"] = float(np.mean(finite))

    return {"summary": summary, "rows": rows, "grid": grid,
            "traces": np.vstack(traces), "final": np.array([r.best_f for r in results]),
            "config": dataclasses.asdict(cfg)}


def run_baselines(runs: int, budget: int, func) -> dict:
    grid = np.linspace(100, budget, TRACE_POINTS)
    rnd, loc, times = [], [], []
    for i in range(runs):
        rs = random_search(func, func.lower, func.upper, budget, SEED0 + i)
        lr = local_random_search(func, func.lower, func.upper, budget, SEED0 + i)
        rnd.append(np.interp(grid, rs.hist_fe, rs.hist_best, left=rs.hist_best[0],
                             right=rs.hist_best[-1]))
        loc.append(np.interp(grid, lr.hist_fe, lr.hist_best, left=lr.hist_best[0],
                             right=lr.hist_best[-1]))
        times.append((rs.time_sec, lr.time_sec))
        print(f"  [baselines] run {i + 1:2d}/{runs} random={rs.best_f:.3e} "
              f"local={lr.best_f:.3e}", flush=True)
    return {"grid": grid, "random": np.vstack(rnd), "local": np.vstack(loc),
            "time_random": float(np.mean([t[0] for t in times])),
            "time_local": float(np.mean([t[1] for t in times]))}


# --------------------------------------------------------------------------
# Запись результатов
# --------------------------------------------------------------------------
def fmt(value):
    """Компактная запись числа: sci для очень малых/больших, пусто для inf."""
    if isinstance(value, float):
        if not np.isfinite(value):
            return ""
        if value == int(value) and abs(value) < 1e6:
            return str(int(value))
        if value != 0 and (abs(value) < 1e-3 or abs(value) > 1e5):
            return f"{value:.6e}"
        return f"{value:.4f}"
    return value


def write_csv(rows: list[dict], summaries: list[dict]) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    run_fields = list(rows[0].keys())
    with open(os.path.join(RESULTS, "runs.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=run_fields)
        wr.writeheader()
        for row in rows:
            wr.writerow({k: fmt(v) for k, v in row.items()})

    fields = ["group", "title", "n", "best", "mean", "median", "std", "worst",
              "fe_to_1e-2", "fe_to_1e-4", "fe_to_1e-6", "fe_to_1e-8", "fe_to_1e-10",
              "sr_1e-2", "sr_1e-4", "sr_1e-6", "sr_1e-8", "sr_1e-10",
              "generations_mean", "time_mean"]
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval="")
        wr.writeheader()
        for item in summaries:
            wr.writerow({k: fmt(v) for k, v in item.items()})


# --------------------------------------------------------------------------
# Графики
# --------------------------------------------------------------------------
def _band(ax, grid, mat, label, color):
    ax.plot(grid, np.median(mat, axis=0), color=color, lw=1.8, label=f"{label}: медиана")
    ax.plot(grid, np.mean(mat, axis=0), color=color, ls="--", lw=1.0, alpha=0.8,
            label=f"{label}: среднее")
    ax.plot(grid, mat.min(axis=0), color=color, ls=":", lw=1.0, alpha=0.8,
            label=f"{label}: лучшее")
    ax.plot(grid, mat.max(axis=0), color=color, ls="-.", lw=0.8, alpha=0.6,
            label=f"{label}: худшее")
    p10, p90 = np.percentile(mat, 10, axis=0), np.percentile(mat, 90, axis=0)
    ax.fill_between(grid, p10, p90, color=color, alpha=0.12, lw=0)


def fig_convergence(data, path):
    grid, mat = data["grid"], data["traces"]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    _band(ax, grid, mat, "ГА (baseline)", "C0")
    ax.set_yscale("log")
    ax.set_xlabel("Число обращений к фитнес-функции (FE)")
    ax.set_ylabel("Лучшее значение f (log)")
    ax.set_title("Сходимость базового ГА: 30 независимых запусков, V=16, d=9")
    ax.legend(fontsize=8, ncol=2)
    ax.set_xlim(grid[0], grid[-1])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_factor(pairs, title, path, data):
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for color, (group, label) in zip(["C0", "C1", "C2", "C3"], pairs):
        grid, mat = data[group]["grid"], data[group]["traces"]
        ax.plot(grid, np.median(mat, axis=0), color=color, lw=1.8, label=label)
        ax.fill_between(grid, np.percentile(mat, 10, axis=0),
                        np.percentile(mat, 90, axis=0), color=color, alpha=0.12, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("Число обращений к фитнес-функции (FE)")
    ax.set_ylabel("Лучшее значение f (медиана, log)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_vs_random(data, baselines, path):
    grid, mat = data["baseline"]["grid"], data["baseline"]["traces"]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    _band(ax, grid, mat, "ГА", "C0")
    for arr, color, name, ls in ((baselines["random"], "C3", "Случайная выборка", "--"),
                                 (baselines["local"], "C2", "Случайный локальный поиск", "-.")):
        ax.plot(grid, np.median(arr, axis=0), color=color, ls=ls, lw=1.6,
                label=f"{name}: медиана")
        ax.plot(grid, arr.min(axis=0), color=color, ls=":", lw=1.0, alpha=0.7,
                label=f"{name}: лучшее")
        ax.fill_between(grid, np.percentile(arr, 10, axis=0),
                        np.percentile(arr, 90, axis=0), color=color, alpha=0.10, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("Число обращений к фитнес-функции (FE)")
    ax.set_ylabel("Лучшее значение f (log)")
    ax.set_title("Генетический алгоритм и базовые методы при бюджете 100 000 FE")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


BOX = [("baseline", "база"), ("pop_40", "pop 40"), ("pop_200", "pop 200"),
       ("pm_0.05", "pm 0.05"), ("pm_0.30", "pm 0.30"), ("sel_rank", "ранг"),
       ("sel_roulette", "рулетка"), ("cx_blx", "BLX"), ("cx_arith", "арифм."),
       ("sigma_global", "sigma глоб."), ("sigma_fixed", "sigma фикс."),
       ("bounds_reflect", "границы")]


def fig_boxplots(data, path):
    values = [np.log10(np.maximum(data[g]["final"], 1e-30)) for g, _ in BOX]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    bp = ax.boxplot(values, tick_labels=[lbl for _, lbl in BOX], patch_artist=True,
                    showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("C0")
        patch.set_alpha(0.35)
    ax.set_ylabel("log10 итогового f")
    ax.set_title("Итоговое значение f по 30 запускам для всех конфигураций")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_flowchart(path):
    fig, ax = plt.subplots(figsize=(7.4, 9.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 22)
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

    box(5, 21.0, 6.0, 1.2, "Старт: вариант V=16,\nd=9, x in [-100, 100]")
    box(5, 19.0, 6.0, 1.2, "Инициализация популяции\n(равномерно в D), FE = N")
    box(5, 17.0, 6.0, 1.0, "Оценка фитнес-функции f(x)")
    diamond(5, 14.8, 5.4, 1.6, "FE >= бюджета?")
    box(9.5, 12.6, 2.6, 1.1, "Стоп:\nлучшая особь", fc="#d9f0df", ec="C2", fs=8)
    box(5, 12.4, 6.0, 1.1, "Селекция родителей\n(турнир / ранг / рулетка)")
    box(5, 10.4, 6.0, 1.1, "Кроссинговер\n(SBX / BLX-alpha / арифм.), pc = 0.9")
    box(5, 8.4, 6.0, 1.1, "Гауссовская мутация\nс адаптивным масштабом sigma")
    box(5, 6.4, 6.0, 1.0, "Обработка границ\n(clip / reflect / wrap)")
    box(5, 4.4, 6.0, 1.1, "Оценка потомков\nFE += N")
    box(5, 2.4, 6.0, 1.1, "Элитизм: лучшие из\nродителей и потомков")

    arrow(5, 20.4, 5, 19.6)
    arrow(5, 18.4, 5, 17.5)
    arrow(5, 16.5, 5, 15.6)
    arrow(7.7, 14.85, 9.4, 13.2)
    ax.text(8.55, 15.05, "да", fontsize=8, ha="center")
    arrow(5, 14.0, 5, 12.95)
    ax.text(5.42, 13.55, "нет", fontsize=8)
    arrow(5, 11.85, 5, 10.95)
    arrow(5, 9.85, 5, 8.95)
    arrow(5, 7.85, 5, 6.9)
    arrow(5, 5.9, 5, 4.95)
    arrow(5, 3.85, 5, 2.95)

    ax.plot([2.0, 0.9, 0.9], [2.4, 2.4, 14.8], color="#333333", lw=1.1)
    ax.add_patch(FancyArrowPatch((0.9, 14.8), (2.3, 14.8), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.1, color="#333333"))
    ax.text(0.52, 8.6, "следующее\nпоколение", fontsize=7.5, rotation=90,
            va="center", ha="center")
    ax.set_title("Блок-схема генетического алгоритма (лабораторная работа № 1)",
                 fontsize=11, pad=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(data, baselines) -> None:
    os.makedirs(FIGURES, exist_ok=True)
    fig_convergence(data["baseline"], os.path.join(FIGURES, "fig1_convergence.png"))
    fig_flowchart(os.path.join(FIGURES, "fig2_flowchart.png"))
    fig_factor([("baseline", "pop = 100 (база)"), ("pop_40", "pop = 40"),
                ("pop_200", "pop = 200")],
               "Влияние размера популяции (бюджет 100 000 FE)",
               os.path.join(FIGURES, "fig3_popsize.png"), data)
    fig_factor([("baseline", "pm = 0.15 (база)"), ("pm_0.05", "pm = 0.05"),
                ("pm_0.30", "pm = 0.30")],
               "Влияние вероятности мутации гена (бюджет 100 000 FE)",
               os.path.join(FIGURES, "fig4_mutation.png"), data)
    fig_factor([("baseline", "турнирная (база)"), ("sel_rank", "ранговая"),
                ("sel_roulette", "рулеточная")],
               "Влияние вида селекции (бюджет 100 000 FE)",
               os.path.join(FIGURES, "fig5_selection.png"), data)
    fig_factor([("baseline", "SBX (база)"), ("cx_blx", "BLX-alpha"),
                ("cx_arith", "арифметический")],
               "Влияние типа кроссинговера (бюджет 100 000 FE)",
               os.path.join(FIGURES, "fig6_crossover.png"), data)
    fig_factor([("baseline", "покоординатная (база)"), ("sigma_global", "глобальная 1/5"),
                ("sigma_fixed", "фиксированная")],
               "Влияние режима адаптации масштаба мутации",
               os.path.join(FIGURES, "fig7_sigma_mode.png"), data)
    fig_factor([("baseline", "обрезка (база)"), ("bounds_reflect", "отражение")],
               "Влияние способа обработки границ",
               os.path.join(FIGURES, "fig8_bounds.png"), data)
    fig_boxplots(data, os.path.join(FIGURES, "fig9_boxplots.png"))
    fig_vs_random(data, baselines, os.path.join(FIGURES, "fig10_vs_random.png"))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def cmd_series(args) -> None:
    func = make_function(VARIANT, DIM)
    t0 = time.perf_counter()
    rows, summaries, data = [], [], {}
    for group in GROUPS:
        print(f"=== {group}: {TITLES[group]} ===", flush=True)
        res = run_group(group, args.runs, args.budget, func)
        rows.extend(res["rows"])
        summaries.append(res["summary"])
        data[group] = res
    print("=== базовые методы ===", flush=True)
    baselines = run_baselines(args.runs, args.budget, func)

    write_csv(rows, summaries)
    if not args.no_figures:
        make_figures(data, baselines)

    print("\nИтог:")
    for s in summaries:
        print(f"  {s['group']:15s} медиана {s['median']:.3e}  лучшее {s['best']:.3e}")
    print(f"готово за {time.perf_counter() - t0:.1f} c; результаты в {RESULTS}")


def cmd_single(args) -> None:
    func = make_function(VARIANT, DIM)
    params = dict(BASE)
    params.update({k: v for k, v in {
        "pop_size": args.pop, "selection": args.selection, "crossover": args.crossover,
        "mutation_prob": args.pm, "sigma_mode": args.sigma_mode,
        "bounds_mode": args.bounds, "elite_count": args.elite}.items() if v is not None})
    cfg = GAConfig(fe_budget=args.budget, seed=args.seed, **params)
    res = GeneticAlgorithm(func, func.lower, func.upper, cfg).run()

    print(f"Вариант V={VARIANT}, d={DIM}, f(x) = x1^2 + 1e6*sum(xi^2), x in [-100, 100]^d")
    print(f"seed={res.seed}  FE={res.fe}  поколений={res.generations}  "
          f"время={res.time_sec:.2f} c")
    print(f"лучшее значение f = {res.best_f:.6e}  (теоретический минимум f* = 0)")
    print("лучшая точка x* =", np.array2string(np.array(res.best_x), precision=6))


def main() -> None:
    ap = argparse.ArgumentParser(description="Лабораторная работа № 1")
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
    o.add_argument("--pm", type=float, default=0.15)
    o.add_argument("--selection", default="tournament",
                   choices=["tournament", "rank", "roulette"])
    o.add_argument("--crossover", default="sbx",
                   choices=["sbx", "blx", "arithmetic", "none"])
    o.add_argument("--sigma-mode", default="per_gene",
                   choices=["fixed", "adaptive", "per_gene"])
    o.add_argument("--bounds", default="clip", choices=["clip", "reflect", "wrap"])
    o.add_argument("--elite", type=int, default=2)
    o.set_defaults(func=cmd_single)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
