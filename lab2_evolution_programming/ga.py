"""Graph coloring GA (lab 2): graph instance, DSatur, genetic algorithm and baselines."""

from __future__ import annotations
import json
import numpy as np
import time
from dataclasses import dataclass, field, asdict
from typing import Iterable, Optional


@dataclass
class Graph:
    n: int
    edges: list[tuple[int, int]]
    planted: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ei = np.array([e[0] for e in self.edges], dtype=np.int32)
        self.ej = np.array([e[1] for e in self.edges], dtype=np.int32)
        self.adj: list[list[int]] = [[] for _ in range(self.n)]
        for i, j in self.edges:
            self.adj[i].append(j)
            self.adj[j].append(i)
        for lst in self.adj:
            lst.sort()

    # ------------------------------------------------------------------
    @property
    def m(self) -> int:
        return len(self.edges)

    def degrees(self) -> np.ndarray:
        return np.array([len(a) for a in self.adj], dtype=int)

    def has_edge(self, i: int, j: int) -> bool:
        return j in self.adj[i]

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "edges": [[int(i), int(j)] for i, j in self.edges],
            "planted": [int(c) for c in self.planted],
            "m": self.m,
        }

    @staticmethod
    def from_dict(d: dict) -> "Graph":
        return Graph(n=int(d["n"]), edges=[(int(a), int(b)) for a, b in d["edges"]],
                     planted=[int(c) for c in d.get("planted", [])])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=1)

    @staticmethod
    def load(path: str) -> "Graph":
        with open(path, encoding="utf-8") as fh:
            return Graph.from_dict(json.load(fh))


def generate_planted(n: int = 40, k: int = 4, p_out: float = 0.5,
                     seed: int = 1616) -> Graph:
    """Граф с известной оптимальной раскраской в k цветов.

    Классы одинакового размера (n/k), рёбер внутри класса нет, между
    классами — с вероятностью p_out. Дополнительно гарантируется, что у
    каждой вершины есть хотя бы один сосед (иначе она тривиальна).
    """
    if n % k != 0:
        raise ValueError("n должно делиться на k")
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(k), n // k)
    rng.shuffle(labels)

    edges: set[tuple[int, int]] = set()
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j] and rng.random() < p_out:
                edges.add((i, j))

    # изолированные вершины соединяем с первой вершиной другого класса
    for v in range(n):
        if not any(v in e for e in edges):
            for u in range(n):
                if labels[u] != labels[v]:
                    edges.add((min(u, v), max(u, v)))
                    break

    return Graph(n=n, edges=sorted(edges), planted=[int(c) for c in labels])


def generate_random(n: int = 40, p: float = 0.35, seed: int = 1616) -> Graph:
    """Случайный граф G(n, p) — альтернативный инстанс."""
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
    return Graph(n=n, edges=edges)


def conflicts_of(graph: Graph, colors: np.ndarray) -> int:
    colors = np.asarray(colors)
    return int(np.sum(colors[graph.ei] == colors[graph.ej]))


def colors_used(colors: np.ndarray) -> int:
    return int(len(np.unique(colors)))


def is_proper(graph: Graph, colors: np.ndarray) -> bool:
    return conflicts_of(graph, colors) == 0


def clique_size(graph: Graph) -> int:
    """Размер максимальной клики (точный поиск с отсечениями, n <= 60)."""
    n = graph.n
    adj = [set(a) for a in graph.adj]
    best = [0]

    def expand(cand: set[int], size: int) -> None:
        if not cand:
            best[0] = max(best[0], size)
            return
        # простая верхняя оценка: size + |cand| <= best -> отсечение
        if size + len(cand) <= best[0]:
            return
        for v in sorted(cand, key=lambda v: -len(adj[v])):
            if size + len(cand) <= best[0]:
                return
            expand(cand & adj[v], size + 1)
            cand = cand - {v}
            if not cand:
                return

    expand(set(range(n)), 0)
    return best[0]


def dsatur(graph: Graph) -> np.ndarray:
    """Алгоритм DSatur (Brélaz, 1979): выбор вершины по насыщенности.

    Возвращает вектор цветов 1..K. Раскраска всегда допустима, число
    цветов — верхняя оценка хроматического числа.
    """
    n = graph.n
    colors = np.zeros(n, dtype=int)
    sat = [set() for _ in range(n)]      # цвета соседей
    deg = [len(a) for a in graph.adj]
    uncolored = set(range(n))

    while uncolored:
        v = max(uncolored, key=lambda u: (len(sat[u]), deg[u]))
        used = sat[v]
        c = 1
        while c in used:
            c += 1
        colors[v] = c
        uncolored.remove(v)
        for u in graph.adj[v]:
            sat[u].add(c)
    return colors


def random_greedy(graph: Graph, rng: np.random.Generator) -> np.ndarray:
    """Случайный порядок + жадная раскраска (первый подходящий цвет)."""
    n = graph.n
    order = rng.permutation(n)
    colors = np.zeros(n, dtype=int)
    for v in order:
        used = {colors[u] for u in graph.adj[v] if colors[u] > 0}
        c = 1
        while c in used:
            c += 1
        colors[v] = c
    return colors


def best_random_greedy(graph: Graph, restarts: int, seed: int) -> tuple[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    best_colors = np.inf
    best = None
    for _ in range(restarts):
        col = random_greedy(graph, rng)
        k = colors_used(col)
        if k < best_colors:
            best_colors, best = k, col
    return int(best_colors), best


@dataclass
class ColoringConfig:
    pop_size: int = 100
    fe_budget: int = 100_000
    k_max: int = 10
    lam: float = 20.0
    selection: str = "tournament"        # tournament | rank
    tournament_size: int = 3
    rank_pressure: float = 2.0
    crossover: str = "ux"                # ux | gpx
    crossover_prob: float = 0.9
    mutation: str = "targeted"           # targeted | reset | class
    mutation_prob: float = 0.25          # вероятность мутации потомка
    mutation_events: int = 2             # число точечных событий мутации
    repair: bool = True                  # жадный ремонт конфликтов
    repair_passes: int = 3
    elite_count: int = 2
    seed: int = 0

    def __post_init__(self) -> None:
        if self.pop_size % 2 != 0:
            raise ValueError("pop_size должен быть чётным")
        if self.pop_size < 30:
            raise ValueError("по заданию размер популяции не менее 30")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ColoringRun:
    config: dict
    seed: int
    best_fitness: float
    best_colors: Optional[int]          # лучшее число цветов среди допустимых
    best_conflicts: int
    best_solution: list
    feasible_found: bool
    fe: int
    generations: int
    time_sec: float
    hist_fe: np.ndarray
    hist_best_fit: np.ndarray
    hist_colors: np.ndarray             # лучшее число цветов среди допустимых (inf, если нет)
    hist_conflicts: np.ndarray          # конфликты лучшей по фитнесу особи
    hist_mean_fit: np.ndarray


class ColoringGA:
    """ГА для задачи минимизации числа цветов с штрафом за конфликты."""

    def __init__(self, graph: Graph, config: ColoringConfig) -> None:
        self.g = graph
        self.cfg = config
        self.n = graph.n
        self.rng = np.random.default_rng(config.seed)
        self.nbrs = [np.asarray(graph.adj[v], dtype=int) for v in range(graph.n)]
        self.adj_list = [list(graph.adj[v]) for v in range(graph.n)]
        self.fe = 0
        self.best_fit = np.inf
        self.best_colors = np.inf
        self.best_solution: Optional[np.ndarray] = None
        self.best_solution_feasible = False

        self.pop = self.rng.integers(1, config.k_max + 1, size=(config.pop_size, self.n))
        self.fit = self._evaluate(self.pop)

        self._hist = {"fe": [], "best_fit": [], "colors": [], "conflicts": [], "mean_fit": []}
        self._record()

    # ------------------------------------------------------------------
    def _fitness(self, pop: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        conf = (pop[:, self.g.ei] == pop[:, self.g.ej]).sum(axis=1)
        cols = np.zeros(pop.shape[0], dtype=int)
        for c in range(1, self.cfg.k_max + 1):
            cols += (pop == c).any(axis=1)
        fit = cols + self.cfg.lam * conf
        return fit.astype(float), conf, cols

    def _evaluate(self, pop: np.ndarray) -> np.ndarray:
        fit, conf, cols = self._fitness(pop)
        self.fe += pop.shape[0]
        # лучшая допустимая раскраска (минимум цветов при нуле конфликтов)
        feas = np.nonzero(conf == 0)[0]
        if feas.size:
            k = int(cols[feas].min())
            if k < self.best_colors:
                idx = feas[int(np.argmin(cols[feas]))]
                self.best_colors = k
                self.best_solution = pop[idx].copy()
                self.best_solution_feasible = True
        # лучшая по фитнесу особь
        k = int(np.argmin(fit))
        if fit[k] < self.best_fit:
            self.best_fit = float(fit[k])
            if conf[k] == 0 and not self.best_solution_feasible:
                self.best_solution = pop[k].copy()
        return fit

    # ------------------------------------------------------------------
    def _select(self, n: int) -> np.ndarray:
        size = self.pop.shape[0]
        if self.cfg.selection == "tournament":
            k = min(self.cfg.tournament_size, size)
            idx = self.rng.integers(0, size, size=(n, k))
            return idx[np.arange(n), np.argmin(self.fit[idx], axis=1)]
        order = np.argsort(self.fit, kind="stable")
        ranks = np.empty(size)
        ranks[order] = np.arange(size)
        s = float(self.cfg.rank_pressure)
        probs = (2.0 - s) / size + 2.0 * (s - 1.0) * (size - 1 - ranks) / (size * (size - 1))
        probs = np.clip(probs, 1e-12, None)
        probs /= probs.sum()
        return self.rng.choice(size, size=n, p=probs)

    # ------------------------------------------------------------------
    # Кроссинговер
    # ------------------------------------------------------------------
    def _crossover(self, parents: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        n_child = parents.shape[0]
        if cfg.crossover_prob <= 0:
            return parents.copy()
        a = parents[0::2]
        b = parents[1::2]
        p = a.shape[0]
        do = self.rng.random(p) < cfg.crossover_prob
        c1, c2 = a.copy(), b.copy()
        for i in range(p):
            if not do[i]:
                continue
            if cfg.crossover == "ux":
                child1, child2 = self._ux(a[i], b[i])
            elif cfg.crossover == "gpx":
                child1 = self._gpx(a[i], b[i])
                child2 = self._gpx(b[i], a[i])
            else:
                raise ValueError(f"Неизвестный кроссинговер: {cfg.crossover}")
            c1[i], c2[i] = child1, child2
        children = np.empty_like(parents)
        children[0::2] = c1
        children[1::2] = c2
        return children

    def _ux(self, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = self.rng.random(self.n) < 0.5
        c1 = np.where(mask, p1, p2)
        c2 = np.where(mask, p2, p1)
        return c1, c2

    def _gpx(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """Greedy Partition Crossover: поочерёдное наследование цветовых классов.

        Из родителя берётся его самый крупный класс (в пределах ещё не
        назначенных вершин), этот класс получает новый цвет. Так потомок
        наследует «осмысленные» группы вершин, а не отдельные гены.
        """
        n = self.n
        cls1: dict[int, list[int]] = {}
        cls2: dict[int, list[int]] = {}
        for v in range(n):
            cls1.setdefault(int(p1[v]), []).append(v)
            cls2.setdefault(int(p2[v]), []).append(v)

        child = np.zeros(n, dtype=int)
        unassigned = set(range(n))
        color = 1
        turn = 0
        while unassigned:
            parent = cls1 if turn % 2 == 0 else cls2
            best_verts: list[int] = []
            for verts in parent.values():
                take = [v for v in verts if v in unassigned]
                if len(take) > len(best_verts):
                    best_verts = take
            if not best_verts:
                # в этом родителе не осталось неназначенных вершин
                turn += 1
                if turn > 4 * self.cfg.k_max:
                    break
                continue
            for v in best_verts:
                child[v] = color
                unassigned.discard(v)
            color += 1
            turn += 1
            if color > self.cfg.k_max:
                rest = list(unassigned)
                if rest:
                    child[rest] = self.rng.integers(1, self.cfg.k_max + 1, size=len(rest))
                break
        return child

    # ------------------------------------------------------------------
    # Мутация
    # ------------------------------------------------------------------
    def _mutate(self, children: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        out = children.copy()
        for i in range(out.shape[0]):
            if self.rng.random() >= cfg.mutation_prob:
                continue
            for _ in range(cfg.mutation_events):
                if cfg.mutation == "reset":
                    self._mut_reset(out[i])
                elif cfg.mutation == "targeted":
                    self._mut_targeted(out[i])
                elif cfg.mutation == "class":
                    self._mut_class(out[i])
                else:
                    raise ValueError(f"Неизвестная мутация: {cfg.mutation}")
        return out

    def _mut_reset(self, c: np.ndarray) -> None:
        v = int(self.rng.integers(0, self.n))
        c[v] = int(self.rng.integers(1, self.cfg.k_max + 1))

    def _conflict_counts(self, c: np.ndarray) -> np.ndarray:
        """Число конфликтных инцидентных рёбер для каждой вершины (векторно)."""
        mask = c[self.g.ei] == c[self.g.ej]
        if not mask.any():
            return np.zeros(self.n, dtype=int)
        ends = np.concatenate([self.g.ei[mask], self.g.ej[mask]])
        return np.bincount(ends, minlength=self.n)

    def _conflict_vertices(self, c: np.ndarray) -> list[int]:
        mask = c[self.g.ei] == c[self.g.ej]
        if not mask.any():
            return []
        ends = np.concatenate([self.g.ei[mask], self.g.ej[mask]])
        return np.unique(ends).tolist()

    def _best_color_for(self, c: np.ndarray, v: int) -> int:
        """Цвет, минимизирующий число конфликтов вершины v (случайный выбор при равенстве).

        Реализовано на «питоновских» списках: для одной вершины это заметно
        быстрее, чем вызовы NumPy на массивах длины deg(v).
        """
        cnt = [0] * (self.cfg.k_max + 1)
        for u in self.adj_list[v]:
            cnt[int(c[u])] += 1
        m = min(cnt[1:])
        cand = [i for i in range(1, self.cfg.k_max + 1) if cnt[i] == m]
        return int(cand[int(self.rng.integers(len(cand)))])

    def _mut_targeted(self, c: np.ndarray) -> None:
        """Перекраска конфликтной вершины в цвет с минимумом конфликтов.

        Цвет вершины всегда меняется (текущий исключается из выбора), иначе
        мутация «замораживала» бы уже допустимые решения.
        """
        bad = self._conflict_vertices(c)
        v = int(self.rng.choice(bad)) if bad else int(self.rng.integers(0, self.n))
        cur = int(c[v])
        cnt = [0] * (self.cfg.k_max + 1)
        for u in self.adj_list[v]:
            cnt[int(c[u])] += 1
        best = None
        for col in range(1, self.cfg.k_max + 1):
            if col == cur:
                continue
            if best is None or cnt[col] < cnt[best]:
                best = col
        # при равенстве выбираем случайный из лучших
        cand = [col for col in range(1, self.cfg.k_max + 1) if col != cur and cnt[col] == cnt[best]]
        c[v] = int(cand[int(self.rng.integers(len(cand)))])

    def _mut_class(self, c: np.ndarray) -> None:
        """Удаление цветового класса: все вершины цвета перекрашиваются."""
        used = np.unique(c)
        col = int(self.rng.choice(used))
        verts = np.nonzero(c == col)[0]
        self.rng.shuffle(verts)
        for v in verts:
            c[v] = 0
            c[v] = self._best_color_for(c, v)

    # ------------------------------------------------------------------
    # Ремонт
    # ------------------------------------------------------------------
    def _repair(self, c: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if not cfg.repair:
            return c
        for _ in range(cfg.repair_passes):
            bad = self._conflict_vertices(c)
            if not bad:
                break
            self.rng.shuffle(bad)
            for v in bad:
                c[v] = self._best_color_for(c, v)
        return c

    # ------------------------------------------------------------------
    def _record(self) -> None:
        self._hist["fe"].append(float(self.fe))
        self._hist["best_fit"].append(float(self.best_fit))
        self._hist["colors"].append(float(self.best_colors))
        k = int(np.argmin(self.fit))
        conf = int((self.pop[k][self.g.ei] == self.pop[k][self.g.ej]).sum())
        self._hist["conflicts"].append(conf)
        self._hist["mean_fit"].append(float(np.mean(self.fit)))

    # ------------------------------------------------------------------
    def run(self) -> ColoringRun:
        cfg = self.cfg
        t0 = time.perf_counter()
        generations = 0
        while True:
            if self.fe + cfg.pop_size > cfg.fe_budget:
                break
            idx = self._select(cfg.pop_size)
            parents = self.pop[idx]
            children = self._crossover(parents)
            children = self._mutate(children)
            if cfg.repair:
                for i in range(children.shape[0]):
                    children[i] = self._repair(children[i])
            child_fit = self._evaluate(children)

            n_elite = min(cfg.elite_count, cfg.pop_size)
            old = np.argsort(self.fit, kind="stable")[:n_elite]
            new = np.argsort(child_fit, kind="stable")[: cfg.pop_size - n_elite]
            self.pop = np.vstack([self.pop[old], children[new]])
            self.fit = np.concatenate([self.fit[old], child_fit[new]])

            generations += 1
            self._record()

        h = {k: np.asarray(v, dtype=float) for k, v in self._hist.items()}
        best_conf = int((self.best_solution[self.g.ei] == self.best_solution[self.g.ej]).sum()) \
            if self.best_solution is not None else int(self.n)
        return ColoringRun(
            config=cfg.to_dict(),
            seed=cfg.seed,
            best_fitness=float(self.best_fit),
            best_colors=int(self.best_colors) if np.isfinite(self.best_colors) else None,
            best_conflicts=best_conf,
            best_solution=[int(c) for c in self.best_solution] if self.best_solution is not None else [],
            feasible_found=bool(self.best_solution_feasible),
            fe=int(self.fe),
            generations=int(generations),
            time_sec=float(time.perf_counter() - t0),
            hist_fe=h["fe"],
            hist_best_fit=h["best_fit"],
            hist_colors=h["colors"],
            hist_conflicts=h["conflicts"],
            hist_mean_fit=h["mean_fit"],
        )


def penalty_fitness(graph: Graph, pop: np.ndarray, k_max: int, lam: float):
    """Векторизованная фитнес-функция (colors + lam * conflicts) для матрицы особей."""
    conf = (pop[:, graph.ei] == pop[:, graph.ej]).sum(axis=1)
    cols = np.zeros(pop.shape[0], dtype=int)
    for c in range(1, k_max + 1):
        cols += (pop == c).any(axis=1)
    return cols + lam * conf, conf, cols


@dataclass
class BaselineResult:
    name: str
    best_colors: int
    best_solution: list
    mean_colors: float
    median_colors: float
    worst_colors: int
    feasible_rate: float
    time_sec: float


def dsatur_baseline(graph: Graph, repeats: int = 1) -> BaselineResult:
    t0 = time.perf_counter()
    best = None
    best_k = 10 ** 9
    for _ in range(repeats):
        col = dsatur(graph)
        k = colors_used(col)
        if k < best_k:
            best_k, best = k, col
    dt = (time.perf_counter() - t0) / repeats
    return BaselineResult("DSatur", int(best_k), [int(c) for c in best],
                          float(best_k), float(best_k), int(best_k), 1.0, dt)


def random_greedy_baseline(graph: Graph, restarts: int, seed: int) -> tuple[int, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_k = 10 ** 9
    best = None
    for _ in range(restarts):
        col = random_greedy(graph, rng)
        k = colors_used(col)
        if k < best_k:
            best_k, best = k, col
    return int(best_k), best, time.perf_counter() - t0


def random_search(graph: Graph, budget: int, seed: int, cfg: ColoringConfig,
                  batch: int = 100) -> dict:
    """Случайная выборка раскрасок при том же бюджете FE."""
    rng = np.random.default_rng(seed)
    best_colors = np.inf
    best_fit = np.inf
    best_sol = None
    fe = 0
    hist_fe, hist_colors, hist_fit = [], [], []
    t0 = time.perf_counter()
    while fe < budget:
        m = min(batch, budget - fe)
        pop = rng.integers(1, cfg.k_max + 1, size=(m, graph.n))
        fit, conf, cols = penalty_fitness(graph, pop, cfg.k_max, cfg.lam)
        fe += m
        feas = np.nonzero(conf == 0)[0]
        if feas.size:
            k = int(cols[feas].min())
            if k < best_colors:
                best_colors = k
                best_sol = pop[feas[int(np.argmin(cols[feas]))]].copy()
        j = int(np.argmin(fit))
        if fit[j] < best_fit:
            best_fit = float(fit[j])
        hist_fe.append(float(fe))
        hist_colors.append(float(best_colors))
        hist_fit.append(best_fit)
    return {
        "best_colors": int(best_colors) if np.isfinite(best_colors) else None,
        "best_fitness": best_fit,
        "best_solution": [int(v) for v in best_sol] if best_sol is not None else None,
        "fe": fe,
        "time_sec": time.perf_counter() - t0,
        "hist_fe": np.asarray(hist_fe),
        "hist_colors": np.asarray(hist_colors),
        "hist_fit": np.asarray(hist_fit),
    }
