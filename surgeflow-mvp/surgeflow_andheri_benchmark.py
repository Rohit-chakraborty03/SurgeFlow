"""
surgeflow_andheri_benchmark.py - CURRENT-WORKFLOW delivery-time baseline, Andheri West

Workflow simulated (no SurgeFlow logic):
  order -> nearest store -> picker packs -> waits for a free rider of THAT store
  -> counter handoff -> ride -> doorstep -> ride back

The output is SIMULATED data, not measured data. It is calibrated to one public figure:
Zepto's Andheri West median time to delivery, so it cannot "prove" that figure.
Sources are third-party reproductions; check the originals before citing them.
  [Z] Zepto UDRHP-I (8 Jun 2026): Andheri West 13.02 min median, 1.40 km, 5 stores,
      12,724 orders/day   https://www.abianalytics.com/Zepto_IPO_Summary.html
  [B] Blinkit 2025 (CEO statement): ~2.5 min pick-pack, 2.03 km, ~8 min ride (~16 km/h)
      https://x.com/vijayshekhar/status/2007149684889137507
Everything tagged ASSUMPTION has no public source.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import osmnx as ox
import simpy

BUNDLE_PATH = Path("data_andheri/andheri_bundle.json")
GRAPH_PATH = Path("data_andheri/andheri_roads.graphml")
OUT_CSV = Path("benchmark_andheri_results.csv")
OUT_SUMMARY = Path("benchmark_andheri_summary.json")
OUT_TRIPS = Path("andheri_simulated_trips.csv")

# --- public figures ---
TARGET_MEDIAN_MIN = 13.02          # [Z]
ORDERS_PER_DAY = 12724             # [Z] area total
SPEED_KMH = 16.0                   # [B]
PICK_PACK_MEAN_MIN = 2.5           # [B]

# --- assumptions ---
ACTIVE_HOURS = 18.0                # ASSUMPTION: hours/day over which orders arrive
PICKERS_PER_STORE = 12             # ASSUMPTION: average; split by each store's demand share
RIDERS_PER_STORE = 45              # ASSUMPTION: average; split by each store's demand share
MAX_QUOTED_WAIT_MIN = 15.0         # ASSUMPTION: store stops taking orders beyond this rider queue
COUNTER_HANDOFF_MIN = 1.0          # ASSUMPTION: rider collects and verifies the bag
HANDOVER_HIGHRISE_MIN = 3.5        # ASSUMPTION (project PDF says 3-4)
HANDOVER_LOWRISE_MIN = 1.0         # ASSUMPTION
RIDE_NOISE_SIGMA = 0.20            # ASSUMPTION: traffic variation per trip
WARMUP_MIN = 30.0                  # excluded from results
MEASURE_MIN = 180.0
SEEDS = 10

# demand = x average rate, speed = x dry speed, riders = x roster. All ASSUMPTIONS.
SCENARIOS = {
    "dry_average":  {"demand": 1.00, "speed": 1.00, "riders": 1.00, "closures": False},
    "dry_peak":     {"demand": 1.35, "speed": 1.00, "riders": 1.00, "closures": False},
    "monsoon_peak": {"demand": 1.35, "speed": 0.80, "riders": 0.90, "closures": True},
}
CLOSURE_ROUTE_PENALTY = 20.0       # route around a documented closure if any way exists
CLOSURE_SLOWDOWN = 4.0             # crawl when there is no other way in


def build_routing_graph(bundle: dict) -> nx.DiGraph:
    """Shortest length per (u, v). Only DOCUMENTED hotspots count as closed: the ML
    'severe' band is a relative susceptibility rank, not an observed flood."""
    G = ox.load_graphml(GRAPH_PATH)

    def in_hotspot(u, v) -> bool:
        lat = (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2
        lon = (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2
        return any(ox.distance.great_circle(lat, lon, h["lat"], h["lon"]) <= h["radius_m"]
                   for h in bundle["hotspots"])

    D = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        km = float(data.get("length", 50.0)) / 1000.0
        a, b = int(u), int(v)
        if not D.has_edge(a, b) or km < D[a][b]["km"]:
            D.add_edge(a, b, km=km, closed=in_hotspot(u, v))
    return D


def plan_routes(D: nx.DiGraph, stores: List[int], drops: List[int], closures: bool) -> Dict[int, dict]:
    """drop node -> nearest store and the dry-speed minutes / km for both legs."""
    def weight(u, v, a):
        return a["km"] * (CLOSURE_ROUTE_PENALTY if closures and a["closed"] else 1.0)

    def leg(G, path):
        edges = [G[a][b] for a, b in zip(path[:-1], path[1:])]
        km = sum(e["km"] for e in edges)
        eff = sum(e["km"] * (CLOSURE_SLOWDOWN if closures and e["closed"] else 1.0) for e in edges)
        return km, eff / SPEED_KMH * 60.0

    R = D.reverse(copy=False)
    best: Dict[int, dict] = {}
    for idx, store in enumerate(stores):
        cost, out = nx.single_source_dijkstra(D, store, weight=weight)
        _, back = nx.single_source_dijkstra(R, store, weight=weight)
        for d in drops:
            if d in out and d in back and (d not in best or cost[d] < best[d]["cost"]):
                km, mins = leg(D, out[d])
                best[d] = {"store": idx, "cost": cost[d], "km": km, "out": mins,
                           "back": leg(R, back[d])[1]}
    return best


def make_orders(bundle: dict, seed: int, demand: float) -> List[dict]:
    """All randomness is drawn here, so any future policy can replay identical orders."""
    rng = np.random.default_rng(seed)
    horizon = WARMUP_MIN + MEASURE_MIN
    rate = ORDERS_PER_DAY / (ACTIVE_HOURS * 60.0) * demand
    n = int(round(rate * horizon))
    b = bundle["baskets"]
    probs = np.array(b["qcom_basket_item_probs"], dtype=float)
    probs /= probs.sum()
    counts = np.array(b["qcom_basket_item_counts"], dtype=float)
    mean_items = float((counts * probs).sum())
    nodes = bundle["drop_nodes"]
    weights = np.array([x["building_count"] for x in nodes], dtype=float)
    weights /= weights.sum()

    def noise(sigma):  # lognormal with mean 1
        return float(rng.lognormal(-sigma ** 2 / 2, sigma))

    orders = []
    for arrival in np.sort(rng.uniform(0, horizon, n)):
        node = nodes[int(rng.choice(len(nodes), p=weights))]
        items = int(rng.choice(counts, p=probs))
        highrise = rng.random() < node.get("highrise_prob", 0.0)
        orders.append({
            "arrival": float(arrival),
            "drop": int(node["osm_node"]),
            "items": items,
            # half fixed, half proportional to items; mean = PICK_PACK_MEAN_MIN
            "pick": PICK_PACK_MEAN_MIN * (0.5 + 0.5 * items / mean_items) * noise(0.25),
            "counter": COUNTER_HANDOFF_MIN * noise(0.4),
            "door": (HANDOVER_HIGHRISE_MIN if highrise else HANDOVER_LOWRISE_MIN) * noise(0.25),
            "traffic": noise(RIDE_NOISE_SIGMA),
            "extra": noise(0.5),
        })
    return orders


def run_single_seed(orders: List[dict], routes: Dict[int, dict], sc: dict, extra_min: float,
                    riders_per_store: int, share: List[float]):
    """Returns (delivered trip log, % of measured orders turned away)."""
    env = simpy.Environment()
    k = len(share)
    n_riders = [max(1, round(riders_per_store * k * w * sc["riders"])) for w in share]
    pickers = [simpy.Resource(env, max(1, round(PICKERS_PER_STORE * k * w))) for w in share]
    riders = [simpy.Resource(env, n) for n in n_riders]
    pending = [0] * k          # accepted orders that do not have a rider yet
    cycle = [0.0] * k          # typical rider cycle per store, for the wait estimate
    for i in range(k):
        legs = [r["out"] + r["back"] for r in routes.values() if r["store"] == i]
        cycle[i] = float(np.mean(legs)) / sc["speed"] + COUNTER_HANDOFF_MIN + extra_min + 2.0
    turned_away = [0, 0]       # [turned away, offered]
    log: List[dict] = []

    def order_proc(o: dict):
        yield env.timeout(o["arrival"])
        r = routes[o["drop"]]
        s = r["store"]
        measured = o["arrival"] >= WARMUP_MIN
        turned_away[1] += measured
        backlog = pending[s] - (riders[s].capacity - riders[s].count)
        if backlog * cycle[s] / riders[s].capacity > MAX_QUOTED_WAIT_MIN:
            turned_away[0] += measured
            return
        pending[s] += 1
        with pickers[r["store"]].request() as p:
            yield p
            yield env.timeout(o["pick"])
        packed = env.now
        with riders[r["store"]].request() as req:
            yield req
            got_rider = env.now
            pending[s] -= 1
            yield env.timeout(o["counter"] + extra_min * o["extra"])
            left = env.now
            ride = r["out"] * o["traffic"] / sc["speed"]
            yield env.timeout(ride + o["door"])
            done = env.now
            back = r["back"] * o["traffic"] / sc["speed"]
            if o["arrival"] >= WARMUP_MIN:
                log.append({
                    "store": r["store"] + 1, "order_time_min": o["arrival"], "items": o["items"],
                    "distance_km": r["km"], "pick_pack_incl_queue_min": packed - o["arrival"],
                    "wait_for_rider_min": got_rider - packed, "at_store_min": left - got_rider,
                    "ride_min": ride, "doorstep_min": o["door"], "return_min": back,
                    "click_to_door_min": done - o["arrival"],
                    "rider_cycle_min": done - got_rider + back,
                })
            yield env.timeout(back)

    for o in orders:
        env.process(order_proc(o))
    env.run()
    return log, 100.0 * turned_away[0] / max(1, turned_away[1])


def summarise(result) -> dict:
    log, turned_away_pct = result
    c = np.array([t["click_to_door_min"] for t in log])
    mean = lambda k: float(np.mean([t[k] for t in log]))
    return {
        "turned_away_pct": turned_away_pct,
        "median_c2d_min": float(np.median(c)),
        "p95_c2d_min": float(np.percentile(c, 95)),
        "within_10min_pct": 100.0 * float((c <= 10).mean()),
        "within_15min_pct": 100.0 * float((c <= 15).mean()),
        **{k: mean(k) for k in ("distance_km", "pick_pack_incl_queue_min", "wait_for_rider_min",
                                "at_store_min", "ride_min", "doorstep_min", "return_min",
                                "rider_cycle_min")},
    }


def main() -> None:
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    D = build_routing_graph(bundle)
    stores = [int(s["osm_node"]) for s in bundle["stores"]]
    drops = [int(d["osm_node"]) for d in bundle["drop_nodes"]]
    routes = {c: plan_routes(D, stores, drops, c) for c in (False, True)}
    missing = set(drops) - set(routes[False])
    if missing:
        raise SystemExit(f"{len(missing)} drop nodes are unreachable from every store.")

    demand_by_store = [0.0] * len(stores)
    for n in bundle["drop_nodes"]:
        demand_by_store[routes[False][n["osm_node"]]["store"]] += n["building_count"]
    share = [x / sum(demand_by_store) for x in demand_by_store]

    def runs(name: str, extra: float, riders: int = RIDERS_PER_STORE, seeds: int = SEEDS):
        sc = SCENARIOS[name]
        return [run_single_seed(make_orders(bundle, s, sc["demand"]), routes[sc["closures"]],
                                sc, extra, riders, share) for s in range(seeds)]

    def median_of(extra: float) -> float:
        return float(np.mean([summarise(x)["median_c2d_min"] for x in runs("dry_average", extra, seeds=3)]))

    # Fit the ONE unknown: delay not explained by picking, handoff, riding or doorstep.
    unfitted = median_of(0.0)
    lo, hi = 0.0, 10.0
    if unfitted > TARGET_MEDIAN_MIN:
        raise SystemExit(f"Model is already slower ({unfitted:.2f}) than the target; check assumptions.")
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if median_of(mid) < TARGET_MEDIAN_MIN else (lo, mid)
    extra = (lo + hi) / 2
    print(f"Median before calibration : {unfitted:.2f} min")
    print(f"Fitted unexplained delay  : {extra:.2f} min per order (rider assignment, gates, etc.)")

    rows, summary = [], {"calibration": {"target_median_min": TARGET_MEDIAN_MIN,
                                         "unfitted_median_min": round(unfitted, 2),
                                         "fitted_extra_delay_min": round(extra, 2)}}
    for name in SCENARIOS:
        logs = runs(name, extra)
        per_seed = [summarise(x) for x in logs]
        rows += [{"scenario": name, "seed": i, "delivered": len(x[0]),
                  **{k: round(v, 2) for k, v in m.items()}} for i, (x, m) in enumerate(zip(logs, per_seed))]
        summary[name] = {k: round(float(np.mean([m[k] for m in per_seed])), 2) for k in per_seed[0]}
        if name == "dry_average":
            trips = [{"scenario": name, **t} for t in logs[0][0]]
        else:
            trips += [{"scenario": name, **t} for t in logs[0][0]]

    summary["rider_sensitivity"] = {}
    for n in (35, 40, 45, 55):
        row = {}
        for name in SCENARIOS:
            res = [summarise(x) for x in runs(name, extra, n, 3)]
            row[name] = {k: round(float(np.mean([m[k] for m in res])), 2)
                         for k in ("median_c2d_min", "turned_away_pct")}
        summary["rider_sensitivity"][str(n)] = row

    for path, data in ((OUT_CSV, rows), (OUT_TRIPS, trips)):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()} for d in data)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for name in SCENARIOS:
        print(f"\n[{name}]")
        for k, v in summary[name].items():
            print(f"  {k:<26}{v:8.2f}")
    print("\nRider sensitivity (median min / % turned away), average riders per store:")
    for n, row in summary["rider_sensitivity"].items():
        print(f"  {n}: " + "   ".join(f"{k} {v['median_c2d_min']}/{v['turned_away_pct']}" for k, v in row.items()))


if __name__ == "__main__":
    main()