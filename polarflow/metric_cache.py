import csv
from pathlib import Path


def metric_index(root):
    root = Path(root).resolve()
    paths = {}
    for file in sorted((root / "metadata").glob("*.csv")):
        with file.open(newline="") as stream:
            for row in csv.DictReader(stream):
                relative = Path(row["file_name"]).parts[-4:]
                if (
                    len(relative) != 4
                    or Path(*relative).is_absolute()
                    or relative[-1] != "metric_cache.pkl"
                    or ".." in relative
                ):
                    raise ValueError("Invalid metric cache index")
                token = relative[-2]
                if token in paths:
                    raise ValueError("Duplicate metric cache entry")
                paths[token] = root.joinpath(*relative)
    return paths


def metric_paths(root, tokens, *, exact=False):
    paths = metric_index(root)
    if exact and (len(paths) != len(tokens) or set(paths) != set(tokens)):
        raise ValueError("Metric cache must cover exactly the requested split")
    missing = [t for t in tokens if t not in paths or not paths[t].is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} metric caches")
    return {t: paths[t] for t in tokens}
