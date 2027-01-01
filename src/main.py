"""Train and evaluate CTHyper on chronological relation-forecasting splits."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rgcn.knowledge_graph import Timeline
from rgcn.utils import filtered_ranks
from src.hyperparameter_range import BENCHMARKS, VARIANTS
from src.rrgcn import CTHyper

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dataset", type=str.upper, choices=tuple(BENCHMARKS),
                        required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data",
                        help="Parent of dataset folders or a single dataset folder")
    parser.add_argument("--category-file", type=Path, help="Override id2cat.txt")
    parser.add_argument("--time-step", type=int, help="Raw units per timestep (default: training grid)")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--window", "--train-history-len", type=int)
    parser.add_argument("--k", type=int, help="Number of hyperedges per category")
    parser.add_argument("--smoothness", type=float)
    parser.add_argument("--categories", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-hidden", type=int, default=200)
    parser.add_argument("--cluster-iters", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0, help="First of consecutive run seeds")
    parser.add_argument("--gpu", type=int, default=0 if torch.cuda.is_available() else -1,
                        help="CUDA device index, or -1 for CPU")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--test", action="store_true", help="Evaluate saved best checkpoints")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a single saved checkpoint")
    parser.add_argument("--tpe-trials", type=int, default=0,
                        help="Run a validation-only categorical TPE search and exit")
    parser.add_argument("--tpe-space", type=Path, help="JSON lists for window, k, smoothness")
    args = parser.parse_args(argv)
    if args.tpe_trials < 0 or (args.tpe_trials and (args.test or args.checkpoint or
                                                     args.variant != "full")):
        parser.error("TPE is available for full model training only")
    spec = BENCHMARKS[args.dataset]
    for key, value in (("window", spec.length), ("k", spec.k), ("smoothness", spec.smoothness)):
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.variant == "no-smoothness":
        args.smoothness = 0.0
    if args.variant == "no-categories":
        args.categories = 1
    if args.checkpoint:
        args.test, args.runs = True, 1
    if min(args.runs, args.batch_size, args.n_epochs, args.patience, args.categories,
           args.window, args.k, args.n_layers, args.cluster_iters) <= 0 or args.smoothness < 0:
        parser.error("Counts must be positive and smoothness must be nonnegative")
    return args


def model_config(args):
    return dict(length=args.window, k=args.k, dim=args.n_hidden, layers=args.n_layers,
                categories=args.categories, iterations=args.cluster_iters,
                dropout=args.dropout, variant=args.variant)


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model, data, optimizer, device, batch_size, weight):
    model.train()
    times = data.times["train"].copy()
    random.shuffle(times)
    total = torch.zeros((), device=device)
    seen = 0
    for t in times:
        graph, pairs, labels, _ = data.snapshot(t, model.length, device)
        for ids in torch.randperm(len(pairs), device=device).split(batch_size):
            # Every update uses the current parameters, even for the same window.
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(graph, pairs[ids], labels[ids], weight)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ids)
            seen += len(ids)
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite training objective")
    return total.item() / seen


@torch.no_grad()
def evaluate(model, data, split, device, batch_size):
    model.eval()
    all_ranks = []
    for t in data.times[split]:
        graph, pairs, _, counts = data.snapshot(t, model.length, device)
        entities, relations = model.encode(graph)
        # An immutable evaluation window can be shared by all its queries.
        for p, truth in zip(pairs.split(batch_size), counts.split(batch_size)):
            scores = model.decoder(entities, p, relations[-1])
            if not torch.isfinite(scores).all():
                raise FloatingPointError(f"Non-finite {split} scores at step {t}")
            all_ranks.append(filtered_ranks(scores, truth))
    ranks = torch.cat(all_ranks).double()
    metrics = {"MRR": ranks.reciprocal().mean().item() * 100}
    for k in (1, 3, 10):
        if k < data.n_relations:
            metrics[f"Hits@{k}"] = (ranks <= k).double().mean().item() * 100
    return metrics


def train(args, data, device, seed, path):
    config = model_config(args)
    model = CTHyper(data.n_entities, data.n_relations, data.categories, **config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    path.parent.mkdir(parents=True, exist_ok=True)
    best, stale = -1.0, 0
    history = []
    for epoch in range(1, args.n_epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        loss = train_epoch(model, data, optimizer, device, args.batch_size, args.smoothness)
        record = dict(epoch=epoch, train_loss=loss, seconds=time.perf_counter() - start)
        if device.type == "cuda":
            record["peak_allocated_GB"] = torch.cuda.max_memory_allocated(device) / 1e9
        valid = evaluate(model, data, "valid", device, args.batch_size)
        record["valid"] = valid
        history.append(record)
        print(f"seed={seed} epoch={epoch} loss={loss:.5f} valid MRR={valid['MRR']:.4f} "
              f"train={record['seconds']:.1f}s", flush=True)
        if valid["MRR"] > best:
            best, stale = valid["MRR"], 0
            torch.save(dict(model=model.state_dict(), config=config, seed=seed, epoch=epoch,
                            valid=valid, dataset=args.dataset, counts=data.counts,
                            relations=data.relations, step=data.step, weight=args.smoothness),
                       path)
        else:
            stale += 1
            if stale >= args.patience:
                break
    return history


def load_checkpoint(path, dataset, data, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["dataset"], saved["counts"], saved["relations"], saved["step"]) != (
            dataset, data.counts, data.relations, data.step):
        raise ValueError("Checkpoint and dataset vocabulary, time grid or split sizes differ")
    stored = saved["model"].get("category_map")
    if stored is not None and data.categories is not None and saved["config"]["categories"] > 1 \
            and not torch.equal(stored, data.categories):
        raise ValueError("Checkpoint category map differs from the selected dataset mapping")
    model = CTHyper(data.n_entities, data.n_relations, stored,
                    **saved["config"])
    model.load_state_dict(saved["model"])
    return model.to(device), saved


def test_checkpoint(path, args, data, device):
    model, saved = load_checkpoint(path, args.dataset, data, device)
    metrics = evaluate(model, data, "test", device, args.batch_size)
    result = dict(seed=saved["seed"], best_epoch=saved["epoch"], valid=saved["valid"],
                  config=saved["config"], smoothness=saved["weight"], test=metrics)
    print(f"{path.name} best epoch={saved['epoch']} test={metrics}", flush=True)
    return result


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu")
    data = Timeline(args.data_root, args.dataset, args.categories, args.time_step, args.category_file)
    category_sizes = ("K-means" if data.categories is None else
                      torch.bincount(data.categories, minlength=args.categories).tolist())
    print(f"{data.folder} counts={data.counts} raw_step={data.step} categories={category_sizes}",
          flush=True)
    if args.check_data:
        if data.counts != BENCHMARKS[args.dataset].counts:
            raise SystemExit("Input statistics do not match the archived dataset")
        return
    if args.tpe_trials:
        from src.search import search
        return search(args, data, device, train, seed_run)
    directory = args.output / args.dataset / args.variant / (
        f"L{args.window}_C{args.categories}_K{args.k}_lambda{args.smoothness}_d{args.n_hidden}")
    results = []
    for seed in range(args.seed, args.seed + args.runs):
        seed_run(seed)
        path = args.checkpoint or directory / f"seed{seed}.pt"
        history = [] if args.test else train(args, data, device, seed, path)
        result = test_checkpoint(path, args, data, device)
        result["history"] = history
        results.append(result)
    summary = {}
    for metric in results[0]["test"]:
        scores = [run["test"][metric] for run in results]
        summary[metric] = dict(mean=float(np.mean(scores)), std=float(np.std(scores)))
    print(json.dumps(summary, indent=2))
    if not args.test:
        report = dict(arguments=vars(args), torch_version=str(torch.__version__),
                      counts=data.counts, step=data.step, runs=results, summary=summary)
        output = directory / f"results_{args.seed}_{args.runs}.json"
        output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
