"""
surgeflow.py - SurgeFlow policy vs the current-workflow baseline (same orders, same model).

Run from the folder that holds surgeflow_andheri_benchmark.py and data_andheri/:
    python surgeflow.py

Built from the blueprint using only what the data supports:
  * spillover : order may go to another of the 3 nearest stores if it should arrive sooner there
  * batching  : every wave, a rider may carry 2 or 3 packed bags when bags outnumber free riders
  * cold cap  : a bag is not added to a trip if a cold order would exceed the exposure limit
Not built (no data): stockout score, rider-to-bag swap, split cold picking, rain-to-speed model.

Values the data does not contain are not chosen here: every option in GRID is run.
All results are SIMULATED.
"""
import csv, itertools, json, sys
import networkx as nx
import numpy as np
import simpy
import surgeflow_andheri_benchmark as base

K_STORES = 3                                  # blueprint: nearest K candidate stores (e.g. 3)
GRID = {
    "max_batch": [2, 3],
    "handling": ["per_order", "per_trip"],    # is counter + fitted delay paid per order or once per trip?
    "cold_limit": [10.0, 12.0],               # blueprint: 10-12 min
    "wave_s": [20, 30],                       # blueprint: 20-30 s
}


def build_network(bundle, D, closures):
    """Dry-speed minutes and km: store<->drop and drop->drop, same routing rules as the baseline."""
    stores = [int(s["osm_node"]) for s in bundle["stores"]]
    drops = [int(d["osm_node"]) for d in bundle["drop_nodes"]]
    per_store = [base.plan_routes(D, [s], drops, closures) for s in stores]

    def weight(u, v, a):
        return a["km"] * (base.CLOSURE_ROUTE_PENALTY if closures and a["closed"] else 1.0)

    cache, memo = {}, {}

    def hop(a, b):
        if (a, b) in memo:
            return memo[a, b]
        if a not in cache:
            cache[a] = nx.single_source_dijkstra(D, a, weight=weight)[1]
        path = cache[a][b]
        edges = [D[x][y] for x, y in zip(path[:-1], path[1:])]
        km = sum(e["km"] for e in edges)
        eff = sum(e["km"] * (base.CLOSURE_SLOWDOWN if closures and e["closed"] else 1.0) for e in edges)
        memo[a, b] = km, eff / base.SPEED_KMH * 60.0
        return memo[a, b]

    return per_store, hop


def add_cold_flags(orders, bundle, seed):
    """Separate random stream, so the baseline order stream is untouched."""
    b = bundle["baskets"]
    p = b["frozen_basket_share"] + b["chilled_only_basket_share"]
    rng = np.random.default_rng(10_000 + seed)
    for i, o in enumerate(orders):
        o["id"], o["cold"] = i, bool(rng.random() < p)
    return orders


def simulate(orders, ctx, sc, extra, spill, cfg):
    """cfg=None: one order per rider, FIFO (as the baseline). cfg=dict: wave batching."""
    per_store, hop = ctx["net"][sc["closures"]]
    routes, share, mean_items = ctx["routes"][sc["closures"]], ctx["share"], ctx["mean_items"]
    env = simpy.Environment()
    k = len(share)
    n_riders = [max(1, round(base.RIDERS_PER_STORE * k * w * sc["riders"])) for w in share]
    n_pick = [max(1, round(base.PICKERS_PER_STORE * k * w)) for w in share]
    pickers = [simpy.Resource(env, n) for n in n_pick]
    riders = [simpy.Resource(env, n) for n in n_riders]
    idle = list(n_riders)
    ready = [[] for _ in range(k)]
    pending = [0] * k
    cycle = []
    for i in range(k):                       # same wait estimate as the baseline
        legs = [r["out"] + r["back"] for r in routes.values() if r["store"] == i]
        cycle.append(float(np.mean(legs)) / sc["speed"] + base.COUNTER_HANDOFF_MIN + extra + 2.0)
    offered = turned = done_count = 0
    log = {}

    def busy(s):
        return (n_riders[s] - idle[s]) if cfg else riders[s].count

    def rider_wait(s):
        backlog = pending[s] - (n_riders[s] - busy(s))
        return backlog * cycle[s] / n_riders[s]

    def choose_store(o):
        """Uses only expected values, never the order's future random draws."""
        d = o["drop"]
        home = routes[d]["store"]
        if not spill:
            return home if rider_wait(home) <= base.MAX_QUOTED_WAIT_MIN else None
        def free(s):
            return n_riders[s] - busy(s) - pending[s]

        def eta(s):
            queue = max(0, len(pickers[s].queue) + pickers[s].count - n_pick[s] + 1) \
                * base.PICK_PACK_MEAN_MIN / n_pick[s]
            return max(queue + pick, rider_wait(s)) + per_store[s][d]["out"] / sc["speed"]

        keep = home if rider_wait(home) <= base.MAX_QUOTED_WAIT_MIN else None
        if free(home) > 0:                    # blueprint: spill only when the near store is short
            return keep
        near = sorted((s for s in range(k) if d in per_store[s]),
                      key=lambda s: per_store[s][d]["cost"])[:K_STORES]
        pick = base.PICK_PACK_MEAN_MIN * (0.5 + 0.5 * o["items"] / mean_items)
        other = [s for s in near if s != home and free(s) > 0]
        if not other:
            return keep
        best = min(other, key=eta)
        return best if keep is None or eta(best) < eta(home) else keep

    def record(o, packed, done):
        nonlocal done_count
        done_count += 1
        if o["arrival"] >= base.WARMUP_MIN:
            log[o["id"]] = {"c2d": done - o["arrival"], "cold": o["cold"], "exposed": done - packed}

    def order_proc(o):
        nonlocal offered, turned, done_count
        yield env.timeout(o["arrival"])
        measured = o["arrival"] >= base.WARMUP_MIN
        offered += measured
        s = choose_store(o)
        if s is None:
            turned += measured
            done_count += 1
            return
        pending[s] += 1
        with pickers[s].request() as p:
            yield p
            yield env.timeout(o["pick"])
        packed = env.now
        if cfg:
            ready[s].append((packed, o))
            return
        r = per_store[s][o["drop"]]
        with riders[s].request() as req:
            yield req
            pending[s] -= 1
            yield env.timeout(o["counter"] + extra * o["extra"])
            yield env.timeout(r["out"] * o["traffic"] / sc["speed"] + o["door"])
            record(o, packed, env.now)
            yield env.timeout(r["back"] * o["traffic"] / sc["speed"])

    def handling(items):
        if cfg["handling"] == "per_trip":
            items = items[:1]
        return sum(o["counter"] + extra * o["extra"] for _, o in items)

    def predict(s, seq):
        """Expected delivery time of each bag and the rider's round-trip time."""
        n = len(seq) if cfg["handling"] == "per_order" else 1
        t = env.now + n * (base.COUNTER_HANDOFF_MIN + extra)
        start, prev, done = env.now, None, []
        for _, o in seq:
            mins = per_store[s][o["drop"]]["out"] if prev is None else hop(prev, o["drop"])[1]
            hp = ctx["highrise"][o["drop"]]
            t += mins / sc["speed"]
            t += hp * base.HANDOVER_HIGHRISE_MIN + (1 - hp) * base.HANDOVER_LOWRISE_MIN
            done.append(t)
            prev = o["drop"]
        return done, t + per_store[s][prev]["back"] / sc["speed"] - start

    def build_batch(s):
        batch = [ready[s].pop(0)]
        solo = {}
        while len(batch) < cfg["max_batch"] and len(ready[s]) > idle[s] - 1:
            best = None
            current = predict(s, batch)[1]
            for cand in ready[s]:
                key = cand[1]["id"]
                if key not in solo:
                    solo[key] = predict(s, [cand])[1]
                alone = solo[key]
                for pos in range(len(batch) + 1):
                    seq = batch[:pos] + [cand] + batch[pos:]
                    done, trip = predict(s, seq)
                    saved = current + alone - trip
                    if saved <= 0 or any(o["cold"] and t - packed > cfg["cold_limit"]
                                         for (packed, o), t in zip(seq, done)):
                        continue
                    score = sum(done)
                    if best is None or score < best[0]:
                        best = (score, seq, cand)
            if best is None:
                break
            batch = best[1]
            ready[s].remove(best[2])
        return batch

    def trip(s, batch):
        yield env.timeout(handling(batch))
        prev = None
        for packed, o in batch:
            mins = per_store[s][o["drop"]]["out"] if prev is None else hop(prev, o["drop"])[1]
            yield env.timeout(mins * o["traffic"] / sc["speed"] + o["door"])
            record(o, packed, env.now)
            prev = o["drop"]
        last = batch[-1][1]
        yield env.timeout(per_store[s][prev]["back"] * last["traffic"] / sc["speed"])
        idle[s] += 1

    def dispatcher():
        while done_count < len(orders):
            yield env.timeout(cfg["wave_s"] / 60.0)
            for s in range(k):
                while idle[s] and ready[s]:
                    batch = build_batch(s)
                    idle[s] -= 1
                    pending[s] -= len(batch)
                    env.process(trip(s, batch))

    for o in orders:
        env.process(order_proc(o))
    if cfg:
        env.process(dispatcher())
    env.run()
    return log, 100.0 * turned / max(1, offered)


def metrics(log, turned, limit):
    c = np.array([t["c2d"] for t in log.values()])
    cold = [t["exposed"] for t in log.values() if t["cold"]]
    return {"turned_away_pct": turned, "median_c2d_min": float(np.median(c)),
            "p95_c2d_min": float(np.percentile(c, 95)),
            "within_15min_pct": 100.0 * float((c <= 15).mean()),
            "cold_over_limit_pct": 100.0 * float(np.mean([x > limit for x in cold]))}


def mean_of(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}


def main():
    bundle = json.loads(base.BUNDLE_PATH.read_text(encoding="utf-8"))
    D = base.build_routing_graph(bundle)
    stores = [int(s["osm_node"]) for s in bundle["stores"]]
    drops = [int(d["osm_node"]) for d in bundle["drop_nodes"]]
    routes = {c: base.plan_routes(D, stores, drops, c) for c in (False, True)}
    weight = [0.0] * len(stores)
    for n in bundle["drop_nodes"]:
        weight[routes[False][n["osm_node"]]["store"]] += n["building_count"]
    b = bundle["baskets"]
    pr = np.array(b["qcom_basket_item_probs"]) / sum(b["qcom_basket_item_probs"])
    ctx = {"routes": routes, "share": [w / sum(weight) for w in weight],
           "mean_items": float((pr * b["qcom_basket_item_counts"]).sum()),
           "highrise": {int(n["osm_node"]): n.get("highrise_prob", 0.0) for n in bundle["drop_nodes"]},
           "net": {c: build_network(bundle, D, c) for c in (False, True)}}
    share = ctx["share"]

    def orders_for(sc, seed):
        return add_cold_flags(base.make_orders(bundle, seed, sc["demand"]), bundle, seed)

    # same calibration as the benchmark
    lo, hi = 0.0, 10.0
    for _ in range(14):
        mid = (lo + hi) / 2
        sc = base.SCENARIOS["dry_average"]
        med = np.mean([base.summarise(base.run_single_seed(
            base.make_orders(bundle, s, sc["demand"]), routes[False], sc, mid,
            base.RIDERS_PER_STORE, share))["median_c2d_min"] for s in range(3)])
        lo, hi = (mid, hi) if med < base.TARGET_MEDIAN_MIN else (lo, mid)
    extra = (lo + hi) / 2

    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows, summary = [], {}
    for name, sc in base.SCENARIOS.items():
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        sets = [orders_for(sc, s) for s in range(base.SEEDS)]
        baseline = [simulate(o, ctx, sc, extra, False, None) for o in sets]
        original = base.run_single_seed(sets[0], routes[sc["closures"]], sc, extra,
                                        base.RIDERS_PER_STORE, share)
        assert np.allclose(sorted(t["click_to_door_min"] for t in original[0]),
                           sorted(t["c2d"] for t in baseline[0][0].values())), "baseline mismatch"

        policies = [("baseline", False, None), ("spillover_only", True, None)]
        policies += [("batching_only", False, c) for c in combos]
        policies += [("spillover_and_batching", True, c) for c in combos]
        for policy, spill, cfg in policies:
            runs = baseline if policy == "baseline" else \
                [simulate(o, ctx, sc, extra, spill, cfg) for o in sets]
            for limit in ([cfg["cold_limit"]] if cfg else GRID["cold_limit"]):
                m = mean_of([metrics(log, t, limit) for log, t in runs])
                # same orders delivered by both, so turned-away orders cannot flatter a policy
                common = [np.mean([log[i]["c2d"] - bl[i]["c2d"] for i in set(log) & set(bl)])
                          for (log, _), (bl, _) in zip(runs, baseline)]
                m["same_orders_mean_change_min"] = round(float(np.mean(common)), 2)
                rows.append({"scenario": name, "policy": policy,
                             **(cfg or {"cold_limit": limit}), **m})
        print("done:", name)

    keys = ["scenario", "policy", *GRID, *[k for k in rows[0] if k not in ("scenario", "policy", *GRID)]]
    tag = "".join("_" + a for a in sys.argv[1:])
    with open(f"surgeflow_results{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    for name in dict.fromkeys(r["scenario"] for r in rows):
        summary[name] = {}
        for policy in ("baseline", "spillover_only", "batching_only", "spillover_and_batching"):
            sel = [r for r in rows if r["scenario"] == name and r["policy"] == policy]
            summary[name][policy] = {
                k: [min(r[k] for r in sel), max(r[k] for r in sel)]
                for k in ("turned_away_pct", "median_c2d_min", "p95_c2d_min", "within_15min_pct",
                          "cold_over_limit_pct", "same_orders_mean_change_min")}
    with open(f"surgeflow_summary{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()