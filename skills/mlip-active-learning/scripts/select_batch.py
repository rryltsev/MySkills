"""Rank saved MLIP forces and select one batch under domain and parent constraints."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, keys):
    require(isinstance(obj, dict) and set(obj) == set(keys), f"Expected fields {sorted(keys)}")


def name(value):
    return isinstance(value, str) and bool(value.strip())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def score(frame, method, models, weights):
    fields(frame, ("id", "parent", "domain", "role", "natoms", "predictions"))
    require(frame["role"] == "pool", "Only eligible pool rows may be ranked")
    require(all(name(frame[k]) for k in ("id", "parent", "domain")), "Missing frame metadata")
    count = frame["natoms"]
    require(type(count) is int and count > 0, "Invalid atom count")
    fields(frame["predictions"], models)
    arrays = []
    for model in models:
        pred = frame["predictions"][model]
        fields(pred, ("ordered_id", "forces"))
        require(pred["ordered_id"] == frame["id"], "Geometry or atom-order mismatch")
        vectors = pred["forces"]
        require(isinstance(vectors, list) and len(vectors) == count and all(
            isinstance(v, list) and len(v) == 3 and all(map(finite, v)) for v in vectors
        ), "Expected finite N x 3 forces")
        arrays.append(vectors)

    result = {k: frame[k] for k in ("id", "domain", "parent", "natoms")}
    peaks = [0.0] * len(models)
    indices = [0] * len(models)
    best = -1.0
    for i, forces in enumerate(zip(*arrays)):
        if method == "PAIR":
            value = math.dist(*forces)
        else:
            mean = [math.fsum(axis) / len(models) for axis in zip(*forces)]
            delta = [math.dist(f, mean) for f in forces]
            if method == "HET3":
                for j, d in enumerate(delta):
                    if d > peaks[j]:
                        peaks[j], indices[j] = d, i
                continue
            value = math.hypot(*delta) / math.sqrt(len(models))
        if value > best:
            best = value
            result.update(score=value, atom0=i)
    if method == "HET3":
        result.update(score=math.hypot(*(math.sqrt(w) * p for w, p in zip(weights, peaks))),
                      unweighted=math.hypot(*peaks) / math.sqrt(len(models)),
                      atom0_by_model=dict(zip(models, indices)), peaks=dict(zip(models, peaks)))
    require(math.isfinite(result["score"]), "Non-finite disagreement")
    return result


def feasible(quotas, capacity, available):
    """Integral max flow from domain slots via remaining frames to parent slots."""
    source, sink = object(), object()
    graph = defaultdict(Counter)

    def edge(a, b, n):
        if n > 0:
            graph[a][b] = n

    for domain, n in quotas.items():
        edge(source, ("d", domain), n)
    for (domain, parent), n in available.items():
        edge(("d", domain), ("p", parent), n)
    for parent, n in capacity.items():
        edge(("p", parent), sink, n)
    needed = sum(quotas.values())
    while needed:
        previous = {source: None}
        queue = deque([source])
        while queue and sink not in previous:
            a = queue.popleft()
            for b, n in graph[a].items():
                if n and b not in previous:
                    previous[b] = a
                    queue.append(b)
        if sink not in previous:
            return False
        b = sink
        while b is not source:
            a = previous[b]
            graph[a][b] -= 1
            graph[b][a] += 1
            b = a
        needed -= 1
    return True


def select(data):
    require(isinstance(data, dict), "Expected a JSON object")
    method = data.get("method")
    require(method in ("PAIR", "C4", "HET3"), "Choose PAIR, C4 or HET3")
    keys = {"method", "models", "unit", "quotas", "parent_cap", "frames"}
    fields(data, keys | ({"calibration_rmse"} if method == "HET3" else set()))
    require(data["unit"] == "eV/angstrom", "Force unit must be eV/angstrom")
    models = data["models"]
    require(isinstance(models, list) and all(map(name, models)) and
            len(set(models)) == len(models) == {"PAIR": 2, "C4": 4, "HET3": 3}[method],
            "Wrong number of distinct models")
    weights = []
    if method == "HET3":
        calibration = data["calibration_rmse"]
        fields(calibration, models)
        require(all(finite(v) and v >= 0 for v in calibration.values()), "Invalid calibration RMSE")
        inverse = [1.0 / max(calibration[m], 1e-12) for m in models]
        weights = [v / sum(inverse) for v in inverse]

    quotas = data["quotas"]
    cap = data["parent_cap"]
    require(type(cap) is int and cap > 0, "Invalid parent cap")
    require(isinstance(quotas, dict) and all(name(d) and type(n) is int and n >= 0
            for d, n in quotas.items()) and sum(quotas.values()) > 0, "Invalid domain quotas")
    remaining = quotas.copy()
    require(isinstance(data["frames"], list), "Expected a list of frames")
    ranked = [score(f, method, models, weights) for f in data["frames"]]
    require(len({r["id"] for r in ranked}) == len(ranked), "Duplicate frame ID")
    require(all(r["domain"] in quotas for r in ranked), "Domain absent from quotas")
    ranked.sort(key=lambda r: (-r["score"], r["id"]))
    capacity = {r["parent"]: cap for r in ranked}
    available = Counter((r["domain"], r["parent"]) for r in ranked)
    require(feasible(remaining, capacity, available), "Infeasible quotas under parent cap")
    chosen = []
    for row in ranked:
        d, p = row["domain"], row["parent"]
        available[d, p] -= 1
        if not remaining[d] or not capacity[p]:
            continue
        remaining[d] -= 1
        capacity[p] -= 1
        if feasible(remaining, capacity, available):
            chosen.append(row["id"])
        else:
            remaining[d] += 1
            capacity[p] += 1
    require(len(chosen) == sum(quotas.values()), "Incomplete batch")
    result = {k: v for k, v in data.items() if k != "frames"}
    if weights:
        result["weights"] = dict(zip(models, weights))
    return dict(result, selected=chosen, ranking=ranked)


def unique_keys(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path, help="JSON packet described in SKILL.md")
    args = parser.parse_args()
    try:
        raw = args.pool.read_bytes()
        result = select(json.loads(raw, object_pairs_hook=unique_keys))
        result["input_sha256"] = hashlib.sha256(raw).hexdigest()
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
