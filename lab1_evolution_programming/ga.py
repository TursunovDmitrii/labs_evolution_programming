"""Bent Cigar GA (lab 1): target function, genetic algorithm and baseline methods."""

from __future__ import annotations
import numpy as np
import time
from dataclasses import dataclass, asdict
from typing import Callable, Optional


class BentCigar:
    """Функция «изогнутая сигара», вариант 16.

    Глобальный минимум f* = 0 достигается в точке x* = (0, ..., 0).
    """

    variant = 16
    name = "Bent Cigar (изогнутая сигара)"

    def __init__(self, d: int = 9) -> None:
        self.d = int(d)
        self.lower = np.full(self.d, -100.0)
        self.upper = np.full(self.d, 100.0)
        self.f_opt = 0.0
        self.x_opt = np.zeros(self.d)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        x = np.atleast_2d(x)
        lead = x[:, 0] ** 2
        tail = 1.0e6 * np.sum(x[:, 1:] ** 2, axis=1)
        return lead + tail

    def formula(self) -> str:
        return "f(x) = x1^2 + 1e6 * sum_{i=2..d} xi^2,  xi in [-100, 100]^d"


def make_function(variant: int = 16, d: int = 9) -> BentCigar:
    """Фабрика целевой функции по номеру варианта.

    В работе реализован только индивидуальный вариант 16; функция оставлена
    точкой расширения для других вариантов комплекса.
    """
    if variant != 16:
        raise ValueError(f"Вариант {variant} в этой работе не реализован")
    return BentCigar(d=d)


@dataclass
class GAConfig:
    """Параметры генетического алгоритма (все явно записываются в отчёт)."""

    pop_size: int = 100
    fe_budget: int = 300_000
    max_generations: Optional[int] = None

    selection: str = "tournament"          # tournament | rank | roulette
    tournament_size: int = 3
    rank_pressure: float = 2.0             # s in [1, 2] для линейной ранговой селекции

    crossover: str = "sbx"                 # sbx | blx | arithmetic | none
    crossover_prob: float = 0.9            # вероятность рекомбинации пары
    sbx_eta: float = 15.0                  # параметр распределения SBX
    blx_alpha: float = 0.5                 # параметр BLX-alpha

    mutation_prob: float = 0.15            # вероятность мутации одного гена
    sigma_mode: str = "adaptive"           # fixed | adaptive | per_gene
    sigma0: Optional[float] = None         # абсолютный начальный масштаб (None -> доля области)
    sigma_init_frac: float = 0.10          # начальный масштаб как доля длины интервала
    sigma_min_frac: float = 1e-12          # нижняя граница масштаба (доля длины интервала)
    sigma_max_frac: float = 0.5            # верхняя граница масштаба (доля длины интервала)
    sigma_gain: float = 1.0                # коэффициент правила 1/5

    elite_count: int = 2
    bounds_mode: str = "clip"              # clip | reflect | wrap
    seed: int = 0

    def __post_init__(self) -> None:
        if self.pop_size % 2 != 0:
            raise ValueError("pop_size должен быть чётным (популяция делится на пары)")
        if self.pop_size < 30:
            raise ValueError("по заданию размер популяции не менее 30")
        if self.elite_count >= self.pop_size:
            raise ValueError("elite_count должен быть меньше размера популяции")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunResult:
    """Результат одного независимого запуска."""

    config: dict
    seed: int
    best_f: float
    best_x: list
    fe: int
    generations: int
    time_sec: float
    # траектории по поколениям
    hist_fe: np.ndarray
    hist_best: np.ndarray       # лучшее найденное значение (best-so-far)
    hist_gen_best: np.ndarray   # лучшее в текущем поколении
    hist_mean: np.ndarray
    hist_median: np.ndarray
    hist_worst: np.ndarray
    hist_sigma: np.ndarray
    hist_success: np.ndarray

    def summary(self) -> dict:
        return {
            "seed": self.seed,
            "best_f": self.best_f,
            "fe": self.fe,
            "generations": self.generations,
            "time_sec": self.time_sec,
            "best_x": self.best_x,
        }


class GeneticAlgorithm:
    """Базовый ГА с вещественным кодированием для задачи min f(x), x in [l, u]."""

    def __init__(
        self,
        objective: Callable[[np.ndarray], np.ndarray],
        lower: np.ndarray,
        upper: np.ndarray,
        config: GAConfig,
    ) -> None:
        self.objective = objective
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.cfg = config
        self.d = len(self.lower)
        self.rng = np.random.default_rng(config.seed)
        self.fe = 0
        self.best_f = np.inf
        self.best_x = np.full(self.d, np.nan)

        span = self.upper - self.lower
        if config.sigma0 is not None:
            self.sigma = np.full(self.d, float(config.sigma0))
        else:
            self.sigma = config.sigma_init_frac * span
        self.sigma_lo = config.sigma_min_frac * span
        self.sigma_hi = config.sigma_max_frac * span

        self.pop = self._init_population()
        self.fit = self._evaluate(self.pop)  # обращения учтены в self.fe

        self._hist: dict[str, list[float]] = {
            "fe": [], "best": [], "gen_best": [], "mean": [],
            "median": [], "worst": [], "sigma": [], "success": [],
        }
        self._record(gen_best=float(np.min(self.fit)), success=0.0)

    # ------------------------------------------------------------------
    # Инициализация и оценка
    # ------------------------------------------------------------------
    def _init_population(self) -> np.ndarray:
        return self.rng.uniform(self.lower, self.upper, size=(self.cfg.pop_size, self.d))

    def _evaluate(self, pop: np.ndarray) -> np.ndarray:
        fit = np.asarray(self.objective(pop), dtype=float).ravel()
        if fit.shape[0] != pop.shape[0]:
            raise ValueError("Фитнес-функция вернула неверное число значений")
        fit = np.where(np.isfinite(fit), fit, np.inf)
        self.fe += int(pop.shape[0])
        k = int(np.argmin(fit))
        if fit[k] < self.best_f:
            self.best_f = float(fit[k])
            self.best_x = pop[k].copy()
        return fit

    # ------------------------------------------------------------------
    # Селекция
    # ------------------------------------------------------------------
    def _select(self, n: int) -> np.ndarray:
        """Индексы n выбранных родителей (строки self.pop)."""
        size = self.pop.shape[0]
        mode = self.cfg.selection

        if mode == "tournament":
            k = min(self.cfg.tournament_size, size)
            idx = self.rng.integers(0, size, size=(n, k))
            return idx[np.arange(n), np.argmin(self.fit[idx], axis=1)]

        if mode == "rank":
            order = np.argsort(self.fit, kind="stable")   # 0 — лучший
            ranks = np.empty(size, dtype=float)
            ranks[order] = np.arange(size)                # 0 — лучший
            s = float(self.cfg.rank_pressure)
            # линейное ранжирование: p(r) = (2 - s)/n + 2(s-1)(n-1-r)/(n(n-1))
            probs = (2.0 - s) / size + 2.0 * (s - 1.0) * (size - 1.0 - ranks) / (size * (size - 1.0))
            probs = np.clip(probs, 1e-12, None)
            probs /= probs.sum()
            return self.rng.choice(size, size=n, p=probs)

        if mode == "roulette":
            # корректное масштабирование для минимизации:
            # f' = (max f - f) / (max f - min f) + eps >= 0
            fmax = float(np.max(self.fit))
            fmin = float(np.min(self.fit))
            scale = max(fmax - fmin, 1e-12)
            weights = (fmax - self.fit) / scale + 1e-12
            probs = weights / weights.sum()
            return self.rng.choice(size, size=n, p=probs)

        raise ValueError(f"Неизвестный вид селекции: {mode}")

    # ------------------------------------------------------------------
    # Кроссинговер
    # ------------------------------------------------------------------
    def _crossover(self, parents: np.ndarray) -> np.ndarray:
        """Скрестить пары родителей; вернуть столько же потомков."""
        cfg = self.cfg
        n, d = parents.shape
        if cfg.crossover == "none" or cfg.crossover_prob <= 0.0:
            return parents.copy()

        a = parents[0::2].copy()
        b = parents[1::2].copy()
        p = a.shape[0]
        do = self.rng.random(p) < cfg.crossover_prob
        c1, c2 = a.copy(), b.copy()

        if cfg.crossover == "sbx":
            eta = cfg.sbx_eta
            u = self.rng.random((p, d))
            beta = np.where(
                u <= 0.5,
                np.power(2.0 * u, 1.0 / (eta + 1.0)),
                np.power(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta + 1.0)),
            )
            mix = self.rng.random((p, d)) < 0.5
            x1 = 0.5 * ((1 + beta) * a + (1 - beta) * b)
            x2 = 0.5 * ((1 - beta) * a + (1 + beta) * b)
            cc1 = np.where(mix, x1, x2)
            cc2 = np.where(mix, x2, x1)
        elif cfg.crossover == "blx":
            al = cfg.blx_alpha
            g1 = self.rng.uniform(-al, 1.0 + al, size=(p, d))
            g2 = self.rng.uniform(-al, 1.0 + al, size=(p, d))
            cc1 = a + g1 * (b - a)
            cc2 = a + g2 * (b - a)
        elif cfg.crossover == "arithmetic":
            lam = self.rng.random((p, d))
            cc1 = lam * a + (1.0 - lam) * b
            cc2 = (1.0 - lam) * a + lam * b
        else:
            raise ValueError(f"Неизвестный кроссинговер: {cfg.crossover}")

        c1[do] = cc1[do]
        c2[do] = cc2[do]
        children = np.empty_like(parents)
        children[0::2] = c1
        children[1::2] = c2
        return children

    # ------------------------------------------------------------------
    # Мутация и границы
    # ------------------------------------------------------------------
    def _mutate(self, children: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prob = self.cfg.mutation_prob
        if prob <= 0.0:
            return children, np.zeros_like(children, dtype=bool)
        mask = self.rng.random(children.shape) < prob
        sigma = self.sigma.reshape(1, -1) if self.cfg.sigma_mode == "per_gene" else float(np.mean(self.sigma))
        noise = self.rng.standard_normal(children.shape) * sigma
        return children + np.where(mask, noise, 0.0), mask

    def _apply_bounds(self, pop: np.ndarray) -> np.ndarray:
        mode = self.cfg.bounds_mode
        lo, hi = self.lower, self.upper
        span = hi - lo
        if mode == "clip":
            return np.clip(pop, lo, hi)
        if mode == "reflect":
            r = np.mod(pop - lo, 2.0 * span)
            r = np.where(r > span, 2.0 * span - r, r)
            return lo + r
        if mode == "wrap":
            return lo + np.mod(pop - lo, span)
        raise ValueError(f"Неизвестный способ обработки границ: {mode}")

    # ------------------------------------------------------------------
    # Адаптация масштаба мутации
    # ------------------------------------------------------------------
    def _adapt_sigma(self, success: np.ndarray, mask: np.ndarray) -> None:
        mode = self.cfg.sigma_mode
        if mode == "fixed":
            return
        gain = float(self.cfg.sigma_gain)
        if mode == "adaptive":
            rate = float(np.mean(success))
            self.sigma *= np.exp(gain * (rate - 0.2))
        elif mode == "per_gene":
            n_mut = mask.sum(axis=0)
            ok = (success.reshape(-1, 1) & mask).sum(axis=0)
            rate = np.divide(ok, n_mut, out=np.full(self.d, 0.2), where=n_mut > 0)
            self.sigma *= np.exp(gain * (rate - 0.2))
        else:
            raise ValueError(f"Неизвестный режим адаптации: {mode}")
        self.sigma = np.clip(self.sigma, self.sigma_lo, self.sigma_hi)

    # ------------------------------------------------------------------
    # Учёт истории
    # ------------------------------------------------------------------
    def _record(self, gen_best: float, success: float) -> None:
        f = self.fit
        self._hist["fe"].append(float(self.fe))
        self._hist["best"].append(float(self.best_f))
        self._hist["gen_best"].append(float(gen_best))
        self._hist["mean"].append(float(np.mean(f)))
        self._hist["median"].append(float(np.median(f)))
        self._hist["worst"].append(float(np.max(f)))
        self._hist["sigma"].append(float(np.mean(self.sigma)))
        self._hist["success"].append(float(success))

    # ------------------------------------------------------------------
    # Основной цикл
    # ------------------------------------------------------------------
    def run(self) -> RunResult:
        cfg = self.cfg
        t0 = time.perf_counter()
        generations = 0

        while True:
            if self.fe + cfg.pop_size > cfg.fe_budget:
                break
            if cfg.max_generations is not None and generations >= cfg.max_generations:
                break

            parent_idx = self._select(cfg.pop_size)
            parents = self.pop[parent_idx]
            parent_fit = self.fit[parent_idx]

            children = self._crossover(parents)
            children, mask = self._mutate(children)
            children = self._apply_bounds(children)
            child_fit = self._evaluate(children)

            # успешность: потомок лучше родителя, от которого он произошёл
            success = child_fit < parent_fit

            # элитизм: лучшие особи предыдущего поколения сохраняются
            n_elite = min(cfg.elite_count, cfg.pop_size)
            order_old = np.argsort(self.fit, kind="stable")[:n_elite]
            order_new = np.argsort(child_fit, kind="stable")[: cfg.pop_size - n_elite]
            self.pop = np.vstack([self.pop[order_old], children[order_new]])
            self.fit = np.concatenate([self.fit[order_old], child_fit[order_new]])

            self._adapt_sigma(success, mask)
            generations += 1
            self._record(gen_best=float(np.min(child_fit)), success=float(np.mean(success)))

        elapsed = time.perf_counter() - t0
        h = {k: np.asarray(v, dtype=float) for k, v in self._hist.items()}
        return RunResult(
            config=cfg.to_dict(),
            seed=cfg.seed,
            best_f=float(self.best_f),
            best_x=[float(v) for v in self.best_x],
            fe=int(self.fe),
            generations=int(generations),
            time_sec=float(elapsed),
            hist_fe=h["fe"],
            hist_best=h["best"],
            hist_gen_best=h["gen_best"],
            hist_mean=h["mean"],
            hist_median=h["median"],
            hist_worst=h["worst"],
            hist_sigma=h["sigma"],
            hist_success=h["success"],
        )


@dataclass
class RandomSearchResult:
    seed: int
    best_f: float
    best_x: list
    fe: int
    time_sec: float
    hist_fe: np.ndarray
    hist_best: np.ndarray


def random_search(
    objective: Callable[[np.ndarray], np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    fe_budget: int,
    seed: int,
    batch_size: int = 100,
) -> RandomSearchResult:
    """Равномерная случайная выборка в области поиска.

    Число обращений к функции в точности равно fe_budget (последний батч
    усекается), что обеспечивает честное сравнение с ГА.
    """
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    d = lower.size

    best_f = np.inf
    best_x = np.full(d, np.nan)
    fe = 0
    hist_fe, hist_best = [], []
    t0 = time.perf_counter()

    while fe < fe_budget:
        m = min(batch_size, fe_budget - fe)
        x = rng.uniform(lower, upper, size=(m, d))
        f = np.asarray(objective(x), dtype=float).ravel()
        fe += m
        k = int(np.argmin(f))
        if f[k] < best_f:
            best_f = float(f[k])
            best_x = x[k].copy()
        hist_fe.append(float(fe))
        hist_best.append(best_f)

    return RandomSearchResult(
        seed=seed,
        best_f=float(best_f),
        best_x=[float(v) for v in best_x],
        fe=int(fe),
        time_sec=float(time.perf_counter() - t0),
        hist_fe=np.asarray(hist_fe, dtype=float),
        hist_best=np.asarray(hist_best, dtype=float),
    )


def local_random_search(
    objective: Callable[[np.ndarray], np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    fe_budget: int,
    seed: int,
    step_frac: float = 0.05,
    restarts: int = 4,
) -> RandomSearchResult:
    """Случайный локальный поиск (hill climbing со случайным шагом).

    Не является обязательным требованием, используется как дополнительный
    ориентир: показывает, что даже локальный поиск с тем же бюджетом не
    справляется с «сигарой» из-за масштаба 1e6 по хвостовым координатам.
    """
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    span = upper - lower
    d = lower.size

    fe = 0
    best_f, best_x = np.inf, np.full(d, np.nan)
    hist_fe, hist_best = [], []
    t0 = time.perf_counter()
    per_restart = fe_budget // restarts

    for _ in range(restarts):
        x = rng.uniform(lower, upper)
        fx = float(np.asarray(objective(x[None, :]), dtype=float).ravel()[0])
        fe += 1
        used = 1
        step = step_frac * span
        while used < per_restart:
            y = np.clip(x + rng.standard_normal(d) * step, lower, upper)
            fy = float(np.asarray(objective(y[None, :]), dtype=float).ravel()[0])
            fe += 1
            used += 1
            if fy < fx:
                x, fx = y, fy
                step = np.minimum(step * 1.2, 0.25 * span)
            else:
                step = np.maximum(step * 0.99, 1e-9 * span)
            if fx < best_f:
                best_f, best_x = fx, x.copy()
            hist_fe.append(float(fe))
            hist_best.append(best_f)

    return RandomSearchResult(
        seed=seed,
        best_f=float(best_f),
        best_x=[float(v) for v in best_x],
        fe=int(fe),
        time_sec=float(time.perf_counter() - t0),
        hist_fe=np.asarray(hist_fe, dtype=float),
        hist_best=np.asarray(hist_best, dtype=float),
    )
