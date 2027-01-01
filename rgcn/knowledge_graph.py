"""Local quadruple data, relation taxonomies and chronological forecasting windows."""
from pathlib import Path
import re
import warnings

import numpy as np
import torch

from rgcn.utils import build_window, pair_targets
from src.hyperparameter_range import BENCHMARKS


def read_dictionary(path):
    """Accept name<TAB>id, including names with spaces and unsorted ids."""
    labels = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            # YAGO appends lifespan fields after the id.
            fields = line.rstrip().split("\t")
            name, index = fields[:2] if len(fields) >= 2 else line.rsplit(maxsplit=1)
            index = int(index)
            if index in labels:
                raise ValueError(f"{path}: repeated id {index}")
            labels[index] = name.strip()
    if not labels or set(labels) != set(range(len(labels))):
        raise ValueError(f"{path}: expected contiguous ids starting at zero")
    return [labels[i] for i in range(len(labels))]


def read_categories(path, n_relations, c):
    mapping = [-1] * n_relations
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            parts = line.partition("#")[0].split()
            if not parts:
                continue
            index, category = map(int, parts[:2])
            if not 0 <= index < n_relations or mapping[index] != -1:
                raise ValueError(f"{path}: invalid or repeated relation id {index}")
            mapping[index] = category
    if set(mapping) != set(range(c)):
        raise ValueError(f"{path}: expected all relations mapped to categories 0 through {c-1}")
    return torch.tensor(mapping)


def cameo_categories(labels, code_file=None):
    """Match by CAMEO root code or ICEWS name, never by another split's ids."""
    def key(label):
        return re.sub("[^a-z0-9]", "", label.lower())

    roots = {}
    path = code_file or Path(__file__).resolve().parents[1] / "data" / "CAMEO_codefile.txt"
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"LABELi?:\s*(\d\d)\w*\s*=\s*(.*)", line)
        if match:
            root, name = match.groups()
            # Several 025x ICEWS aliases duplicate 105x names, including one
            # spelling variant of "administrative". Use DEMAND for these names.
            if name.lower().startswith("demand ") and root == "02":
                root = "10"
            roots.setdefault(key(name), set()).add(int(root))
    result = []
    for label in labels:
        if re.fullmatch(r"\d{3,4}", label):
            codes = {int(label[:2])}
        else:
            codes = roots.get(key(label), set())
        if len(codes) != 1 or not 1 <= min(codes) <= 20:
            raise ValueError(f"Unknown or ambiguous CAMEO relation {label!r}. Supply id2cat.txt.")
        root = next(iter(codes))
        # Project taxonomy: 01-05, 06-08, 09-14 (including Protest), 15-20.
        result.append(int(root > 5) + int(root > 8) + int(root > 14))
    return torch.tensor(result)


def dataset_path(root, name):
    """Accept a single dataset folder or its parent."""
    root = Path(root)
    if (root / "train.txt").is_file():
        return root
    return root / name


class Timeline:
    def __init__(self, root, name, categories=4, step=None, category_file=None):
        folder = self.folder = dataset_path(root, name)
        spec = BENCHMARKS[name]
        self.n_entities = len(read_dictionary(folder / "entity2id.txt"))
        self.relations = read_dictionary(folder / "relation2id.txt")
        self.n_relations = len(self.relations)
        path = Path(category_file) if category_file else folder / "id2cat.txt"
        if categories == 1:
            self.categories = torch.zeros(self.n_relations, dtype=torch.long)
        elif category_file or (spec.taxonomy and categories == 4 and path.is_file()):
            self.categories = read_categories(path, self.n_relations, categories)
        elif spec.taxonomy and categories == 4:
            code_file = folder.parent / "CAMEO_codefile.txt"
            self.categories = cameo_categories(self.relations, code_file if code_file.is_file() else None)
        else:
            # WIKI / YAGO and non-taxonomic sensitivity runs use relation K-means.
            if categories > self.n_relations:
                raise ValueError("Cannot cluster fewer relations than categories")
            self.categories = None

        splits = []
        self.times = {}
        for split in ("train", "valid", "test"):
            # An optional fifth column (end time or placeholder) is not used.
            rows = np.loadtxt(folder / f"{split}.txt", dtype=np.int64,
                              usecols=(0, 1, 2, 3), ndmin=2)
            if not len(rows) or rows[:, :3].min() < 0 or rows[:, 1].max() >= self.n_relations \
                    or rows[:, (0, 2)].max() >= self.n_entities:
                raise ValueError(f"Empty split or id outside vocabulary in {split}")
            if np.any(np.diff(rows[:, 3]) < 0):
                rows = rows[rows[:, 3].argsort(kind="stable")]
            if splits and rows[0, 3] <= splits[-1][-1, 3]:
                raise ValueError(f"Overlapping or out-of-order timestamps at {split}")
            splits.append(rows)
        self.counts = (self.n_entities, self.n_relations, *(len(s) for s in splits))
        if self.counts != spec.counts:
            warnings.warn(f"{folder} has {self.counts}, expected {spec.counts} for the archived dataset",
                          stacklevel=2)

        # Infer only from training times. Empty physical intervals stay empty.
        train_times = np.unique(splits[0][:, 3])
        if step is None:
            step = int(np.gcd.reduce(np.diff(train_times))) if len(train_times) > 1 else 1
        if step <= 0:
            raise ValueError("Time step must be positive")
        self.step, self.origin = step, int(train_times[0])
        for split, rows in zip(("train", "valid", "test"), splits):
            raw = rows[:, 3] - self.origin
            if np.any(raw % step):
                raise ValueError(f"{split} has timestamps off the training grid. Set --time-step.")
            rows[:, 3] = raw // step
            self.times[split] = np.unique(rows[:, 3]).tolist()
        self.events = torch.from_numpy(np.concatenate(splits))
        self.timestamps = self.events[:, 3].numpy()

    def snapshot(self, target, length, device):
        start, middle = np.searchsorted(self.timestamps, [target - length, target])
        end = np.searchsorted(self.timestamps, target, side="right")
        history = self.events[start:middle].to(device)
        graph = build_window(history, target, length)
        pairs, labels, counts = pair_targets(self.events[middle:end], self.n_relations)
        return graph, pairs.to(device), labels.to(device), counts.to(device)
