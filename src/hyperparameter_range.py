"""Paper hyperparameters and archived split sizes. K counts hyperedges per category."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Benchmark:
    length: int
    k: int
    smoothness: float
    # entities, relations, train, validation, test
    counts: tuple[int, int, int, int, int]
    taxonomy: bool = True


BENCHMARKS = {
    "ICEWS14": Benchmark(7, 16, 0.3, (7128, 230, 63685, 13823, 13222)),
    "ICEWS18": Benchmark(7, 16, 0.3, (23033, 256, 373018, 45995, 49545)),
    "GDELT": Benchmark(8, 32, 0.4, (7691, 240, 1734399, 238765, 305241)),
    "WIKI": Benchmark(6, 16, 0.4, (12554, 24, 539286, 67538, 63110), False),
    "YAGO": Benchmark(4, 16, 0.2, (10623, 10, 161540, 19523, 20026), False),
}

VARIANTS = ("full", "no-decay", "no-smoothness", "no-hypergraph", "no-categories",
            "embedding-profiles", "random-incidence", "single-stage", "equal-weights")
