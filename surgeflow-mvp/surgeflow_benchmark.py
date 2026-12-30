"""
SurgeFlow MVP — Fair 3-Way Counterfactual Benchmark (SimPy + Google OR-Tools)

Compares three policies on IDENTICAL pre-generated external event streams:
  1. Greedy (Unblocked)   : Static store zone, immediate dispatch, flooded roads
                            slowed instead of blocked, refusal penalty applied.
  2. Greedy + Flood Block : Exact same moving flood-blocked road graph as SurgeFlow,
                            static store zone, immediate dispatch, refusal penalty.
                            (Isolates what SurgeFlow adds BEYOND road blocking.)
  3. SurgeFlow MVP        : Moving flood-blocked graph, cross-store spillover +
                            honest ETA gate, priority cold-lane picking (equal
                            cold_exposed_at = ready_at), JIT-gated 30s OR-Tools
                            PDPTW executing exact stop sequences, rider fatigue
                            caps, 45-min shift-end drift protection, and auditable
                            zero-penalty RiderAuditLedger.

Outputs:
  - Terminal summary (Enforced Design Rules, Status Counter Breakdown, 3-Way
    Operational Outcomes over ALL orders with 95% CI, v_safe & 5x-20x sweeps)
  - benchmark_results.csv
  - sensitivity_v_safe.csv
  - sensitivity_surge_tiers.csv
  - rider_audit_ledger_sample.json
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import simpy
from ortools.constraint_solver import pywrapcp, routing_enums_pb2


# =============================================================================
# 1. CONFIGURABLE POLICY PARAMETERS (All assumptions explicit & sweepable)
# =============================================================================
@dataclass(frozen=True)
class PolicyConfig:
    v_safe_clear_kmh: float = 32.0
    v_safe_rain_kmh: float = 22.0
    flood_crawl_speed_kmh: float = 7.0       # Unblocked greedy crawls through floods
    max_clear_batch: int = 3
    max_rain_batch: int = 2
    frozen_exposure_cap_min: float = 10.0    # Time-out-of-refrigeration proxy (frozen)
    chilled_exposure_cap_min: float = 15.0   # Time-out-of-refrigeration proxy (chilled)
    home_zone_drift_km: float = 4.5          # Shift-end max drift from home store
    shift_end_drift_window_min: float = 45.0 # Matches PDF: final 45 min of shift
    fatigue_rain_trips_limit: int = 3        # Solo-only + cooldown after 3 rain trips
    fatigue_cooldown_min: float = 1.5        # Mandatory rest buffer when fatigued
    jit_release_window_min: float = 1.8      # Enter wave only when <=1.8m from ready
    wave_interval_min: float = 0.5           # 30-second rolling horizon
    solver_time_limit_ms: int = 45           # Fast deterministic wave solve cap
    surge_multiplier: float = 15.0           # Localized single-store demand spike
    rain_rider_dropoff: float = 0.30         # 30% fleet offline during storm window
    pickers_per_store: int = 4
    riders_per_store: int = 5
    lambda_stock_risk: float = 1.5
    stockout_penalty_min: float = 4.0
    sim_order_horizon_min: float = 50.0
    sim_drain_end_min: float = 180.0         # Long drain so 0 accepted orders truncate
    rain_start_min: float = 15.0
    rain_shift_min: float = 28.0             # Storm polygon shifts eastward at t=28
    rain_end_min: float = 40.0
    surge_start_min: float = 15.0
    surge_end_min: float = 30.0


# =============================================================================
# 2. URBAN ROAD GRAPH WITH 2-STAGE MOVING FLOOD POLYGON & CACHED DIJKSTRA
# =============================================================================
class CityRoadGraph:
    """
    12x12 urban intersection grid (~5.5 km x 5.5 km) with realistic road detours
    (~1.18x-1.48x per block) and a 2-phase moving monsoon waterlogging cell:
      - Phase 0: Clear weather (t < 15 or t >= 40)
      - Phase 1: Storm hits Store 0's western/central low belt (15 <= t < 28)
      - Phase 2: Storm shifts eastward across Store 0-Store 1 corridor (28 <= t < 40)
    """

    def __init__(self, grid_size: int = 12, map_seed: int = 2026) -> None:
        self.grid_size = grid_size
        self.n_nodes = grid_size * grid_size
        self.store_nodes = [
            3 * grid_size + 3,
            3 * grid_size + 8,
            8 * grid_size + 3,
            8 * grid_size + 8,
        ]
        self.coords: List[Tuple[float, float]] = [
            ((i // grid_size) * 0.5, (i % grid_size) * 0.5)
            for i in range(self.n_nodes)
        ]

        rng = random.Random(map_seed)
        self.adj: List[List[Tuple[int, float, float, float]]] = [
            [] for _ in range(self.n_nodes)
        ]
        self.flooded_phase1: set[Tuple[int, int]] = set()
        self.flooded_phase2: set[Tuple[int, int]] = set()

        for r in range(grid_size):
            for c in range(grid_size):
                u = r * grid_size + c
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if nr < grid_size and nc < grid_size:
                        v = nr * grid_size + nc
                        dist_km = 0.5 * rng.uniform(1.18, 1.48)
                        traffic_clear = rng.uniform(30.0, 38.0)
                        traffic_rain = rng.uniform(24.0, 29.0)
                        self.adj[u].append((v, dist_km, traffic_clear, traffic_rain))
                        self.adj[v].append((u, dist_km, traffic_clear, traffic_rain))

                        edge = (min(u, v), max(u, v))
                        touches_store = (u in self.store_nodes) or (v in self.store_nodes)
                        if touches_store:
                            continue

                        # Storm Phase 1: low-lying belt near Store 0 (rows 1..4, cols 1..4)
                        in_p1 = (1 <= r <= 4 and 1 <= c <= 4 and 1 <= nr <= 4 and 1 <= nc <= 4)
                        if in_p1 and ((r == 1 and c == 1) or rng.random() < 0.38):
                            self.flooded_phase1.add(edge)

                        # Storm Phase 2: polygon drifts east (rows 2..5, cols 3..6)
                        in_p2 = (2 <= r <= 5 and 3 <= c <= 6 and 2 <= nr <= 5 and 3 <= nc <= 6)
                        if in_p2 and ((r == 2 and c == 4) or rng.random() < 0.38):
                            self.flooded_phase2.add(edge)

        self._cache: Dict[
            Tuple[int, bool, float, float, FrozenSet[Tuple[int, int]]],
            Tuple[np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    def euclidean_km(self, u: int, v: int) -> float:
        x1, y1 = self.coords[u]
        x2, y2 = self.coords[v]
        return math.hypot(x1 - x2, y1 - y2)

    def storm_phase(self, now: float, cfg: PolicyConfig) -> int:
        if now < cfg.rain_start_min or now >= cfg.rain_end_min:
            return 0
        return 1 if now < cfg.rain_shift_min else 2

    def get_matrices(
        self,
        storm_phase: int,
        block_flooded: bool,
        cfg: PolicyConfig,
        extra_blocked: FrozenSet[Tuple[int, int]] = frozenset(),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (
            storm_phase,
            block_flooded,
            cfg.v_safe_rain_kmh,
            cfg.v_safe_clear_kmh,
            extra_blocked,
        )
        if key in self._cache:
            return self._cache[key]

        rain_active = storm_phase > 0
        flood_set = (
            self.flooded_phase1
            if storm_phase == 1
            else (self.flooded_phase2 if storm_phase == 2 else set())
        )

        n = self.n_nodes
        time_mat = np.full((n, n), math.inf, dtype=np.float64)
        dist_mat = np.full((n, n), math.inf, dtype=np.float64)
        flood_mat = np.zeros((n, n), dtype=np.bool_)

        for src in range(n):
            time_mat[src, src] = 0.0
            dist_mat[src, src] = 0.0
            pq: List[Tuple[float, float, bool, int]] = [(0.0, 0.0, False, src)]
            while pq:
                cur_t, cur_d, used_f, u = heapq.heappop(pq)
                if cur_t > time_mat[src, u]:
                    continue
                for v, d_km, tr_clear, tr_rain in self.adj[u]:
                    edge = (min(u, v), max(u, v))
                    if edge in extra_blocked:
                        continue
                    is_flood = edge in flood_set
                    if is_flood and block_flooded:
                        continue
                    if is_flood:
                        speed = cfg.flood_crawl_speed_kmh
                    elif rain_active:
                        speed = min(tr_rain, cfg.v_safe_rain_kmh)
                    else:
                        speed = min(tr_clear, cfg.v_safe_clear_kmh)

                    nt = cur_t + (60.0 * d_km / speed)
                    nd = cur_d + d_km
                    nf = used_f or is_flood
                    if nt < time_mat[src, v] - 1e-9:
                        time_mat[src, v] = nt
                        dist_mat[src, v] = nd
                        flood_mat[src, v] = nf
                        heapq.heappush(pq, (nt, nd, nf, v))

        self._cache[key] = (time_mat, dist_mat, flood_mat)
        return time_mat, dist_mat, flood_mat


# =============================================================================
# 3. AUDITABLE ZERO-PENALTY RIDER REFUSAL LEDGER
# =============================================================================
class RiderAuditLedger:
    """
    Append-only 5-event audit trace asserting that refusing an unsafe assignment
    incurs 0.0 algorithmic penalty and leaves rider eligibility unchanged.
    """

    def __init__(self) -> None:
        self.events: List[Dict[str, object]] = []
        self.total_refusals: int = 0
        self.assertion_failures: int = 0

    def record_unsafe_refusal(
        self,
        timestamp_min: float,
        rider_id: int,
        order_id: int,
        eligibility_before: float,
        eligibility_after: float,
        penalty_applied: float,
        reason_code: str,
        next_wave_id: int,
    ) -> None:
        self.total_refusals += 1
        trace = [
            {
                "event": "ASSIGNMENT_OFFERED",
                "t_min": round(timestamp_min, 3),
                "rider_id": rider_id,
                "order_id": order_id,
                "eligibility_score": eligibility_before,
            },
            {
                "event": "UNSAFE_FLAGGED",
                "t_min": round(timestamp_min, 3),
                "rider_id": rider_id,
                "order_id": order_id,
                "reason_code": reason_code,
            },
            {
                "event": "REFUSAL_ACCEPTED",
                "t_min": round(timestamp_min, 3),
                "rider_id": rider_id,
                "penalty_applied": penalty_applied,
                "acceptance_rate_delta": 0.0,
            },
            {
                "event": "ORDER_REQUEUED",
                "t_min": round(timestamp_min, 3),
                "order_id": order_id,
                "new_status": "PENDING_WAVE",
                "target_wave_id": next_wave_id,
            },
            {
                "event": "NEXT_WAVE_ELIGIBILITY",
                "t_min": round(timestamp_min, 3),
                "rider_id": rider_id,
                "eligibility_score_after": eligibility_after,
            },
        ]
        self.events.extend(trace)
        if penalty_applied != 0.0 or not math.isclose(eligibility_after, eligibility_before):
            self.assertion_failures += 1
            raise AssertionError(
                f"Zero-penalty invariant violated for rider {rider_id}: "
                f"penalty={penalty_applied}, before={eligibility_before}, after={eligibility_after}"
            )


# =============================================================================
# 4. PAIRED EXTERNAL EVENT STREAM (Common Random Numbers)
# =============================================================================
@dataclass(frozen=True)
class OrderEvent:
    order_id: int
    created_at: float
    node_id: int
    home_store_id: int
    category: str                  # "ambient" | "chilled" | "frozen"
    pick_duration_min: float
    has_stockout: bool
    stockout_delay_min: float
    handover_min: float
    est_handover_min: float
    p95_handover_min: float
    rider_unsafe_flag: bool


@dataclass(frozen=True)
class RiderTemplate:
    rider_id: int
    home_store_id: int
    drops_off_in_rain: bool
    shift_end_min: float


@dataclass(frozen=True)
class ScenarioEvents:
    seed: int
    orders: List[OrderEvent]
    riders: List[RiderTemplate]


def generate_scenario_events(
    seed: int, graph: CityRoadGraph, cfg: PolicyConfig
) -> ScenarioEvents:
    rng = random.Random(seed)
    n_stores = len(graph.store_nodes)

    node_home_store: List[int] = []
    for u in range(graph.n_nodes):
        best_s = min(
            range(n_stores),
            key=lambda s: graph.euclidean_km(u, graph.store_nodes[s]),
        )
        node_home_store.append(best_s)

    store_zone_nodes: List[List[int]] = [[] for _ in range(n_stores)]
    for u, s in enumerate(node_home_store):
        if u not in graph.store_nodes:
            store_zone_nodes[s].append(u)

    # Overlapping rider shifts (60..120 min) so the 45-min drift window activates realistically
    riders: List[RiderTemplate] = []
    rid = 0
    for s in range(n_stores):
        for _ in range(cfg.riders_per_store):
            riders.append(
                RiderTemplate(
                    rider_id=rid,
                    home_store_id=s,
                    drops_off_in_rain=rng.random() < cfg.rain_rider_dropoff,
                    shift_end_min=rng.uniform(60.0, 120.0),
                )
            )
            rid += 1

    raw_arrivals: List[Tuple[float, int]] = []
    base_rate = 0.35  # orders/min per store steady state

    for s in range(n_stores):
        t = 0.0
        while t < cfg.sim_order_horizon_min:
            in_surge = cfg.surge_start_min <= t <= cfg.surge_end_min
            if in_surge and s == 0:
                rate = base_rate * cfg.surge_multiplier
            elif in_surge and s == 1:
                rate = base_rate * min(3.0, 1.0 + cfg.surge_multiplier * 0.12)
            else:
                rate = base_rate
            dt = rng.expovariate(rate)
            t += dt
            if t < cfg.sim_order_horizon_min:
                raw_arrivals.append((t, s))

    raw_arrivals.sort(key=lambda x: x[0])

    orders: List[OrderEvent] = []
    for oid, (created_at, s) in enumerate(raw_arrivals):
        node_id = rng.choice(store_zone_nodes[s])
        in_surge = cfg.surge_start_min <= created_at <= cfg.surge_end_min
        in_rain = cfg.rain_start_min <= created_at < cfg.rain_end_min

        cat_r = rng.random()
        if cat_r < 0.16:
            category = "frozen"
        elif cat_r < 0.42:
            category = "chilled"
        else:
            category = "ambient"

        if in_surge and s == 0:
            pick_dur = min(6.5, max(1.5, rng.lognormvariate(math.log(2.9), 0.38)))
            has_stockout = rng.random() < 0.10
        else:
            pick_dur = min(4.8, max(1.2, rng.lognormvariate(math.log(2.1), 0.25)))
            has_stockout = rng.random() < 0.02

        stockout_delay = rng.uniform(2.5, 4.2) if has_stockout else 0.0

        is_highrise = rng.random() < 0.45
        handover = rng.uniform(2.8, 4.1) if is_highrise else rng.uniform(0.7, 1.3)
        est_handover = 3.5 if is_highrise else 1.0
        p95_handover = 4.15 if is_highrise else 1.35

        rider_unsafe_flag = in_rain and (rng.random() < 0.10)

        orders.append(
            OrderEvent(
                order_id=oid,
                created_at=created_at,
                node_id=node_id,
                home_store_id=s,
                category=category,
                pick_duration_min=pick_dur,
                has_stockout=has_stockout,
                stockout_delay_min=stockout_delay,
                handover_min=handover,
                est_handover_min=est_handover,
                p95_handover_min=p95_handover,
                rider_unsafe_flag=rider_unsafe_flag,
            )
        )

    return ScenarioEvents(seed=seed, orders=orders, riders=riders)


# =============================================================================
# 5. SHARED RUNTIME STATE & STRICT ALL-ORDERS METRICS
# =============================================================================
@dataclass
class OrderRuntime:
    event: OrderEvent
    assigned_store_id: int
    quoted_eta_min: float
    deadline_at: float
    pred_ready_at: float = 0.0
    ready_at: Optional[float] = None
    cold_exposed_at: Optional[float] = None
    delivered_at: Optional[float] = None
    rider_idle_wait_min: float = 0.0
    detour_km: float = 0.0
    used_flooded_route: bool = False
    status: str = "PENDING"  # PENDING | DELIVERED | DEFERRED_HAZARD | DEFERRED_COLD
    unsafe_handled: bool = False
    ready_event: Optional[simpy.Event] = None


@dataclass
class RiderRuntime:
    template: RiderTemplate
    current_node: int
    available_at: float = 0.0
    busy: bool = False
    eligibility_score: float = 1.0
    penalties_received: int = 0
    deliveries_completed: int = 0
    rain_trips_since_rest: int = 0
    fatigue_cooldowns_taken: int = 0


@dataclass
class RunMetrics:
    total_orders: int
    status_counts: Counter
    delivered_pct: float
    p95_click_to_door_min: float
    on_time_quoted_all_pct: float        # Denominator = ALL incoming orders
    on_time_15min_all_pct: float         # Denominator = ALL incoming orders
    on_time_quoted_deliv_pct: float      # Denominator = delivered orders (reference)
    avg_rider_idle_wait_min: float       # Honest wait (zero hidden hold_time)
    cold_chain_breach_pct: float         # Identical exposure clock: ready_at -> delivered_at
    mean_detour_km: float
    flooded_route_violations: int
    refusal_penalties_applied: int
    refusal_count: int
    fatigue_cooldowns: int
    p99_wave_solve_ms: float


def compute_metrics(
    runtimes: List[OrderRuntime],
    riders: List[RiderRuntime],
    cfg: PolicyConfig,
    wave_solve_times_ms: List[float],
    refusal_count: int,
) -> RunMetrics:
    total = len(runtimes)
    status_counts = Counter(o.status for o in runtimes)
    delivered = [o for o in runtimes if o.status == "DELIVERED" and o.delivered_at is not None]

    c2d = [o.delivered_at - o.event.created_at for o in delivered]
    p95 = float(np.percentile(c2d, 95)) if c2d else math.nan

    on_time_q = sum(
        1 for o in delivered if (o.delivered_at - o.event.created_at) <= o.quoted_eta_min + 1e-6
    )
    on_time_15 = sum(
        1 for o in delivered if (o.delivered_at - o.event.created_at) <= 15.0 + 1e-6
    )

    idle_waits = [o.rider_idle_wait_min for o in delivered]
    avg_idle = statistics.mean(idle_waits) if idle_waits else 0.0

    # STRICTLY EQUAL cold-chain clock for ALL policies: exposure starts at ready_at
    perishables = [o for o in delivered if o.event.category in ("frozen", "chilled")]
    breaches = 0
    for o in perishables:
        cap = (
            cfg.frozen_exposure_cap_min
            if o.event.category == "frozen"
            else cfg.chilled_exposure_cap_min
        )
        assert o.cold_exposed_at == o.ready_at, "Cold exposure clock must equal ready_at!"
        if (o.delivered_at - o.cold_exposed_at) > cap + 1e-6:
            breaches += 1
    cold_breach_pct = (100.0 * breaches / len(perishables)) if perishables else 0.0

    detours = [o.detour_km for o in delivered if o.detour_km > 1e-4]
    mean_detour = statistics.mean(detours) if detours else 0.0

    flood_violations = sum(1 for o in delivered if o.used_flooded_route)
    refusal_penalties = sum(r.penalties_received for r in riders)
    fatigue_cooldowns = sum(r.fatigue_cooldowns_taken for r in riders)
    p99_solve = float(np.percentile(wave_solve_times_ms, 99)) if wave_solve_times_ms else 0.0

    return RunMetrics(
        total_orders=total,
        status_counts=status_counts,
        delivered_pct=(100.0 * len(delivered) / total) if total else 0.0,
        p95_click_to_door_min=p95,
        on_time_quoted_all_pct=(100.0 * on_time_q / total) if total else 0.0,
        on_time_15min_all_pct=(100.0 * on_time_15 / total) if total else 0.0,
        on_time_quoted_deliv_pct=(100.0 * on_time_q / len(delivered)) if delivered else 0.0,
        avg_rider_idle_wait_min=avg_idle,
        cold_chain_breach_pct=cold_breach_pct,
        mean_detour_km=mean_detour,
        flooded_route_violations=flood_violations,
        refusal_penalties_applied=refusal_penalties,
        refusal_count=refusal_count,
        fatigue_cooldowns=fatigue_cooldowns,
        p99_wave_solve_ms=p99_solve,
    )


# =============================================================================
# 6. BASELINES 1 & 2: GREEDY (UNBLOCKED) AND GREEDY + FLOOD BLOCK
# =============================================================================
def run_greedy(
    scenario: ScenarioEvents,
    graph: CityRoadGraph,
    cfg: PolicyConfig,
    block_flooded: bool,
) -> RunMetrics:
    env = simpy.Environment()
    n_stores = len(graph.store_nodes)
    pickers = [simpy.Resource(env, capacity=cfg.pickers_per_store) for _ in range(n_stores)]
    riders = [
        RiderRuntime(template=rt, current_node=graph.store_nodes[rt.home_store_id])
        for rt in scenario.riders
    ]
    runtimes: List[OrderRuntime] = []
    store_waiting_orders: List[List[OrderRuntime]] = [[] for _ in range(n_stores)]
    refusal_count = 0

    def cur_phase() -> int:
        return graph.storm_phase(env.now, cfg)

    def pick_order(ort: OrderRuntime):
        s = ort.assigned_store_id
        with pickers[s].request() as req:
            yield req
            dur = ort.event.pick_duration_min + ort.event.stockout_delay_min
            yield env.timeout(dur)
        ort.ready_at = env.now
        ort.cold_exposed_at = ort.ready_at  # Identical exposure clock
        if ort.ready_event and not ort.ready_event.triggered:
            ort.ready_event.succeed()

    def execute_greedy_trip(rider: RiderRuntime, batch: List[OrderRuntime]):
        rider.busy = True
        s = batch[0].assigned_store_id
        store_node = graph.store_nodes[s]

        phase = cur_phase()
        t_mat, _, f_mat = graph.get_matrices(phase, block_flooded=block_flooded, cfg=cfg)
        to_store_t = t_mat[rider.current_node, store_node]
        if math.isinf(to_store_t):
            for o in batch:
                o.status = "DEFERRED_HAZARD"
            rider.busy = False
            rider.available_at = env.now
            return
        to_store_f = bool(f_mat[rider.current_node, store_node])
        yield env.timeout(to_store_t)
        rider.current_node = store_node

        arr_at_store = env.now
        for o in batch:
            if o.ready_at is None and o.ready_event is not None:
                yield o.ready_event
        wait_per_order = max(0.0, env.now - arr_at_store)

        cur_node = store_node
        for o in batch:
            phase = cur_phase()
            t_mat, d_mat, f_mat = graph.get_matrices(
                phase, block_flooded=block_flooded, cfg=cfg
            )
            leg_t = t_mat[cur_node, o.event.node_id]
            if math.isinf(leg_t):
                o.status = "DEFERRED_HAZARD"
                continue

            if block_flooded:
                _, unb_d_mat, _ = graph.get_matrices(phase, block_flooded=False, cfg=cfg)
                o.detour_km = max(0.0, d_mat[cur_node, o.event.node_id] - unb_d_mat[cur_node, o.event.node_id])

            leg_f = bool(f_mat[cur_node, o.event.node_id])
            yield env.timeout(leg_t + o.event.handover_min)
            cur_node = o.event.node_id
            rider.current_node = cur_node
            o.rider_idle_wait_min = wait_per_order
            o.used_flooded_route = to_store_f or leg_f
            o.delivered_at = env.now
            o.status = "DELIVERED"
            rider.deliveries_completed += 1

        rider.busy = False
        rider.available_at = env.now

    def greedy_dispatcher():
        nonlocal refusal_count
        while env.now < cfg.sim_drain_end_min:
            phase = cur_phase()
            rain = phase > 0
            t_mat, _, _ = graph.get_matrices(phase, block_flooded=block_flooded, cfg=cfg)
            for s in range(n_stores):
                while store_waiting_orders[s]:
                    free_riders = [
                        r for r in riders
                        if not r.busy
                        and r.template.home_store_id == s
                        and not (rain and r.template.drops_off_in_rain)
                    ]
                    if not free_riders:
                        break
                    store_node = graph.store_nodes[s]
                    chosen = min(
                        free_riders,
                        key=lambda r: (t_mat[r.current_node, store_node], -r.eligibility_score),
                    )
                    batch = store_waiting_orders[s][:3]
                    store_waiting_orders[s] = store_waiting_orders[s][3:]

                    refused_idx = next(
                        (
                            i for i, o in enumerate(batch)
                            if o.event.rider_unsafe_flag and not o.unsafe_handled
                        ),
                        None,
                    )
                    if refused_idx is not None:
                        refusal_count += 1
                        chosen.eligibility_score = max(0.0, chosen.eligibility_score - 0.25)
                        chosen.penalties_received += 1
                        refused_o = batch.pop(refused_idx)
                        refused_o.unsafe_handled = True
                        store_waiting_orders[s].append(refused_o)

                    if batch:
                        env.process(execute_greedy_trip(chosen, batch))
            yield env.timeout(0.1)

    def order_feeder():
        for ev in scenario.orders:
            yield env.timeout(max(0.0, ev.created_at - env.now))
            phase = cur_phase()
            if block_flooded:
                t_mat, _, _ = graph.get_matrices(phase, block_flooded=True, cfg=cfg)
                if math.isinf(t_mat[graph.store_nodes[ev.home_store_id], ev.node_id]):
                    runtimes.append(
                        OrderRuntime(
                            event=ev,
                            assigned_store_id=ev.home_store_id,
                            quoted_eta_min=10.0,
                            deadline_at=ev.created_at + 10.0,
                            status="DEFERRED_HAZARD",
                        )
                    )
                    continue

            ort = OrderRuntime(
                event=ev,
                assigned_store_id=ev.home_store_id,
                quoted_eta_min=10.0,
                deadline_at=ev.created_at + 10.0,
                ready_event=env.event(),
            )
            runtimes.append(ort)
            env.process(pick_order(ort))
            store_waiting_orders[ev.home_store_id].append(ort)

    env.process(order_feeder())
    env.process(greedy_dispatcher())
    env.run(until=cfg.sim_drain_end_min)
    return compute_metrics(runtimes, riders, cfg, [], refusal_count)


# =============================================================================
# 7. SURGEFLOW MVP — GOOGLE OR-TOOLS PDPTW WAVE SOLVER
# =============================================================================
StopAction = Tuple[str, OrderRuntime]  # ("PICKUP" | "DELIVERY", OrderRuntime)


def solve_wave_ortools(
    now: float,
    wave_orders: List[OrderRuntime],
    candidate_riders: List[RiderRuntime],
    graph: CityRoadGraph,
    time_mat: np.ndarray,
    cfg: PolicyConfig,
    rain_active: bool,
) -> Tuple[Dict[int, List[StopAction]], float]:
    """
    Solves a JIT-gated rolling-horizon Multi-Depot PDPTW and returns the EXACT
    interleaved (PICKUP / DELIVERY) stop sequence per rider, enforcing:
      - Cold-chain exposure cap measured from bag ready_at (including rack wait)
      - Fatigue-capped solo batch size for fatigued riders
      - 45-min shift-end home-zone drift cap (OR-Tools v9.15 VehicleVar safe)
      - Optional paired pickup-delivery disjunctions
    """
    t0 = time.perf_counter()
    if not wave_orders or not candidate_riders:
        return {}, 0.0

    # Prioritize ready bags and perishables, capped at 14 orders per wave
    orders_slice = sorted(
        wave_orders,
        key=lambda o: (
            0 if o.ready_at is not None else 1,
            0 if o.event.category == "frozen" else (1 if o.event.category == "chilled" else 2),
            o.deadline_at,
        ),
    )[:14]

    num_r = len(candidate_riders)
    num_o = len(orders_slice)
    horizon_sec = 3600

    num_nodes = 1 + num_r + 2 * num_o
    r_node_to_grid = [0] * num_nodes
    is_pickup = [False] * num_nodes
    is_delivery = [False] * num_nodes
    order_of_node = [-1] * num_nodes

    for r_i, rider in enumerate(candidate_riders):
        r_node_to_grid[1 + r_i] = rider.current_node

    for o_i, o in enumerate(orders_slice):
        p_node = 1 + num_r + 2 * o_i
        d_node = p_node + 1
        r_node_to_grid[p_node] = graph.store_nodes[o.assigned_store_id]
        r_node_to_grid[d_node] = o.event.node_id
        is_pickup[p_node] = True
        is_delivery[d_node] = True
        order_of_node[p_node] = o_i
        order_of_node[d_node] = o_i

    starts = [1 + r_i for r_i in range(num_r)]
    ends = [0] * num_r

    manager = pywrapcp.RoutingIndexManager(num_nodes, num_r, starts, ends)
    routing = pywrapcp.RoutingModel(manager)

    def transit_cb(from_idx: int, to_idx: int) -> int:
        u = manager.IndexToNode(from_idx)
        v = manager.IndexToNode(to_idx)
        if v == 0:
            return 0
        gu, gv = r_node_to_grid[u], r_node_to_grid[v]
        t_min = time_mat[gu, gv]
        if math.isinf(t_min):
            return 5_000_000
        travel_sec = int(round(t_min * 60.0))
        service_sec = 0
        if is_pickup[u]:
            service_sec = 15
        elif is_delivery[u]:
            service_sec = int(
                round(orders_slice[order_of_node[u]].event.est_handover_min * 60.0)
            )
        return travel_sec + service_sec

    transit_cb_idx = routing.RegisterTransitCallback(transit_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    routing.AddDimension(transit_cb_idx, 600, horizon_sec, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")

    for r_i, rider in enumerate(candidate_riders):
        avail_sec = max(
            0, min(horizon_sec - 120, int(round((rider.available_at - now) * 60.0)))
        )
        time_dim.CumulVar(routing.Start(r_i)).SetRange(avail_sec, horizon_sec - 60)

    # Batch capacity per rider (fatigued riders capped to solo drops = 1)
    def batch_cb(from_idx: int) -> int:
        u = manager.IndexToNode(from_idx)
        return 1 if is_pickup[u] else 0

    batch_cb_idx = routing.RegisterUnaryTransitCallback(batch_cb)
    base_cap = cfg.max_rain_batch if rain_active else cfg.max_clear_batch
    vehicle_caps = [
        1 if (rain_active and r.rain_trips_since_rest >= cfg.fatigue_rain_trips_limit) else base_cap
        for r in candidate_riders
    ]
    routing.AddDimensionWithVehicleCapacity(
        batch_cb_idx, 0, vehicle_caps, True, "Batch"
    )

    drop_penalty = 250_000
    for o_i, o in enumerate(orders_slice):
        p_node = 1 + num_r + 2 * o_i
        d_node = p_node + 1
        p_idx = manager.NodeToIndex(p_node)
        d_idx = manager.NodeToIndex(d_node)

        routing.AddPickupAndDelivery(p_idx, d_idx)
        routing.solver().Add(routing.VehicleVar(p_idx) == routing.VehicleVar(d_idx))
        routing.solver().Add(time_dim.CumulVar(p_idx) <= time_dim.CumulVar(d_idx))

        routing.AddDisjunction([p_idx], drop_penalty)
        routing.AddDisjunction([d_idx], drop_penalty)
        routing.solver().Add(routing.ActiveVar(p_idx) == routing.ActiveVar(d_idx))

        # Pick-rider synchronization release time
        ready_t = o.ready_at if o.ready_at is not None else o.pred_ready_at
        ready_rel_raw = int(round((ready_t - now) * 60.0))
        ready_rel_min = max(0, min(horizon_sec - 180, ready_rel_raw))
        time_dim.CumulVar(p_idx).SetMin(ready_rel_min)

        ho_p95_sec = int(round(o.event.p95_handover_min * 60.0))
        deadline_rel = max(
            60,
            min(horizon_sec - 60, int(round((o.deadline_at - now) * 60.0)) - ho_p95_sec),
        )
        time_dim.SetCumulVarSoftUpperBound(d_idx, deadline_rel, 50)

        # Hard cold-chain exposure cap measured from bag READY time (includes rack wait!)
        if o.event.category in ("frozen", "chilled"):
            cap_min = (
                cfg.frozen_exposure_cap_min
                if o.event.category == "frozen"
                else cfg.chilled_exposure_cap_min
            )
            cap_sec = int(round(cap_min * 60.0))
            max_d_sec = ready_rel_raw + cap_sec - ho_p95_sec
            if max_d_sec >= ready_rel_min + 60:
                time_dim.CumulVar(d_idx).SetMax(min(horizon_sec, max_d_sec))
            else:
                # Already near/past exposure limit: rush ASAP via heavy soft penalty
                time_dim.SetCumulVarSoftUpperBound(d_idx, ready_rel_min + 60, 600)

        # 45-min shift-end home-zone drift cap (OR-Tools v9.15 safe)
        for r_i, rider in enumerate(candidate_riders):
            if (rider.template.shift_end_min - now) <= cfg.shift_end_drift_window_min:
                home_node = graph.store_nodes[rider.template.home_store_id]
                if graph.euclidean_km(home_node, o.event.node_id) > cfg.home_zone_drift_km:
                    routing.solver().Add(routing.VehicleVar(p_idx) != r_i)
                    routing.solver().Add(routing.VehicleVar(d_idx) != r_i)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromMilliseconds(cfg.solver_time_limit_ms)

    solution = routing.SolveWithParameters(params)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    assignments: Dict[int, List[StopAction]] = {}
    if solution is not None:
        for r_i, rider in enumerate(candidate_riders):
            idx = routing.Start(r_i)
            stops: List[StopAction] = []
            while not routing.IsEnd(idx):
                node = manager.IndexToNode(idx)
                if is_pickup[node]:
                    stops.append(("PICKUP", orders_slice[order_of_node[node]]))
                elif is_delivery[node]:
                    stops.append(("DELIVERY", orders_slice[order_of_node[node]]))
                idx = solution.Value(routing.NextVar(idx))
            if stops:
                assignments[rider.template.rider_id] = stops
    else:
        # Deterministic feasibility-checked fallback
        used_r: set[int] = set()
        for o in orders_slice:
            s_node = graph.store_nodes[o.assigned_store_id]
            best_r = None
            best_t = math.inf
            for r in candidate_riders:
                if r.template.rider_id in used_r:
                    continue
                t_to_s = time_mat[r.current_node, s_node]
                t_to_c = time_mat[s_node, o.event.node_id]
                if math.isinf(t_to_s) or math.isinf(t_to_c):
                    continue
                if t_to_s < best_t:
                    best_t = t_to_s
                    best_r = r
            if best_r is not None:
                used_r.add(best_r.template.rider_id)
                assignments[best_r.template.rider_id] = [("PICKUP", o), ("DELIVERY", o)]

    return assignments, solve_ms


# =============================================================================
# 8. SURGEFLOW MVP SIMULATION (Equal Cold Clock, Zero Hidden Hold Time)
# =============================================================================
def run_surgeflow(
    scenario: ScenarioEvents, graph: CityRoadGraph, cfg: PolicyConfig
) -> Tuple[RunMetrics, RiderAuditLedger]:
    env = simpy.Environment()
    n_stores = len(graph.store_nodes)
    # PriorityResource gives frozen(0) > chilled(1) > ambient(2) in picker queue
    pickers = [
        simpy.PriorityResource(env, capacity=cfg.pickers_per_store)
        for _ in range(n_stores)
    ]
    store_stock_misses = [0] * n_stores
    riders = [
        RiderRuntime(template=rt, current_node=graph.store_nodes[rt.home_store_id])
        for rt in scenario.riders
    ]
    rider_by_id = {r.template.rider_id: r for r in riders}
    runtimes: List[OrderRuntime] = []
    pending_wave: List[OrderRuntime] = []
    wave_solve_times_ms: List[float] = []
    ledger = RiderAuditLedger()
    wave_counter = 0

    def cur_phase() -> int:
        return graph.storm_phase(env.now, cfg)

    def cat_priority(cat: str) -> int:
        return 0 if cat == "frozen" else (1 if cat == "chilled" else 2)

    def est_store_queue_wait(s: int, category: str) -> float:
        prio = cat_priority(category)
        ahead_in_q = sum(1 for req in pickers[s].queue if req.priority <= prio)
        # Active pickers finish on average halfway through a pick (~1.25 min)
        return (ahead_in_q / cfg.pickers_per_store) * 2.5 + (
            (pickers[s].count / cfg.pickers_per_store) * 1.25
        )

    def pick_order(ort: OrderRuntime):
        s = ort.assigned_store_id
        prio = cat_priority(ort.event.category)
        with pickers[s].request(priority=prio) as req:
            yield req
            if ort.event.has_stockout:
                store_stock_misses[s] += 1
            dur = ort.event.pick_duration_min + ort.event.stockout_delay_min
            yield env.timeout(dur)
        ort.ready_at = env.now
        ort.cold_exposed_at = ort.ready_at  # STRICTLY EQUAL to baselines
        if ort.ready_event and not ort.ready_event.triggered:
            ort.ready_event.succeed()

    def execute_surgeflow_route(rider: RiderRuntime, stops: List[StopAction]):
        rider.busy = True
        picked_ids: set[int] = set()
        wait_by_order: Dict[int, float] = {}
        had_rain_leg = cur_phase() > 0

        # NO hidden hold_time: rider rides immediately and follows OR-Tools's exact stops
        for action, o in stops:
            if o.status != "PENDING":
                continue

            if action == "PICKUP":
                s_node = graph.store_nodes[o.assigned_store_id]
                phase = cur_phase()
                had_rain_leg = had_rain_leg or (phase > 0)
                t_mat, _, _ = graph.get_matrices(phase, block_flooded=True, cfg=cfg)
                leg_t = t_mat[rider.current_node, s_node]
                if math.isinf(leg_t):
                    o.status = "DEFERRED_HAZARD"
                    continue
                if leg_t > 0.0:
                    yield env.timeout(leg_t)
                rider.current_node = s_node

                arr_t = env.now
                if o.ready_at is None and o.ready_event is not None:
                    yield o.ready_event
                wait_by_order[o.event.order_id] = max(0.0, env.now - arr_t)
                picked_ids.add(o.event.order_id)

            elif action == "DELIVERY":
                if o.event.order_id not in picked_ids:
                    continue
                phase = cur_phase()
                had_rain_leg = had_rain_leg or (phase > 0)
                t_mat, d_mat, f_mat = graph.get_matrices(phase, block_flooded=True, cfg=cfg)
                _, base_d_mat, _ = graph.get_matrices(phase, block_flooded=False, cfg=cfg)

                leg_t = t_mat[rider.current_node, o.event.node_id]
                if math.isinf(leg_t):
                    o.status = "DEFERRED_HAZARD"
                    continue

                o.detour_km = max(
                    0.0, d_mat[rider.current_node, o.event.node_id] - base_d_mat[rider.current_node, o.event.node_id]
                )
                o.used_flooded_route = bool(f_mat[rider.current_node, o.event.node_id])

                yield env.timeout(leg_t + o.event.handover_min)
                rider.current_node = o.event.node_id
                o.rider_idle_wait_min = wait_by_order.get(o.event.order_id, 0.0)
                o.delivered_at = env.now
                o.status = "DELIVERED"
                rider.deliveries_completed += 1

        # Rider fatigue protection: mandatory rest cooldown after consecutive rain trips
        if had_rain_leg:
            rider.rain_trips_since_rest += 1
            if rider.rain_trips_since_rest > cfg.fatigue_rain_trips_limit:
                rider.fatigue_cooldowns_taken += 1
                yield env.timeout(cfg.fatigue_cooldown_min)
                rider.rain_trips_since_rest = 0

        rider.busy = False
        rider.available_at = env.now

    def wave_dispatcher():
        nonlocal wave_counter, pending_wave
        while env.now < cfg.sim_drain_end_min:
            wave_counter += 1
            phase = cur_phase()
            rain = phase > 0

            # JIT Wave Gate: only enter OR-Tools when ready or within jit_release_window_min
            dispatchable = [
                o for o in pending_wave
                if o.status == "PENDING"
                and (
                    o.ready_at is not None
                    or (o.pred_ready_at - env.now) <= cfg.jit_release_window_min
                )
            ]

            if dispatchable:
                t_mat, _, _ = graph.get_matrices(phase, block_flooded=True, cfg=cfg)
                candidate_riders = [
                    r for r in riders
                    if not r.busy and not (rain and r.template.drops_off_in_rain)
                ]
                if candidate_riders:
                    assignments, solve_ms = solve_wave_ortools(
                        env.now, dispatchable, candidate_riders, graph, t_mat, cfg, rain
                    )
                    wave_solve_times_ms.append(solve_ms)

                    dispatched_ids: set[int] = set()
                    for rid, stops in assignments.items():
                        rider = rider_by_id[rid]
                        refused_ids: set[int] = set()

                        seen_o: set[int] = set()
                        for _, o in stops:
                            oid = o.event.order_id
                            if oid in seen_o:
                                continue
                            seen_o.add(oid)
                            if o.event.rider_unsafe_flag and not o.unsafe_handled:
                                score_before = rider.eligibility_score
                                score_after = rider.eligibility_score
                                ledger.record_unsafe_refusal(
                                    timestamp_min=env.now,
                                    rider_id=rid,
                                    order_id=oid,
                                    eligibility_before=score_before,
                                    eligibility_after=score_after,
                                    penalty_applied=0.0,
                                    reason_code="WATERLOGGED_MICRO_LANE",
                                    next_wave_id=wave_counter + 1,
                                )
                                o.unsafe_handled = True
                                refused_ids.add(oid)

                        clean_stops = [
                            (act, o) for act, o in stops
                            if o.event.order_id not in refused_ids
                        ]
                        if clean_stops:
                            for _, o in clean_stops:
                                dispatched_ids.add(o.event.order_id)
                            env.process(execute_surgeflow_route(rider, clean_stops))

                    pending_wave = [
                        o for o in pending_wave if o.event.order_id not in dispatched_ids
                    ]

            yield env.timeout(cfg.wave_interval_min)

    def checkout_promise_gate():
        for ev in scenario.orders:
            yield env.timeout(max(0.0, ev.created_at - env.now))
            phase = cur_phase()
            rain = phase > 0
            t_mat, _, _ = graph.get_matrices(phase, block_flooded=True, cfg=cfg)

            best_store: Optional[int] = None
            best_score = math.inf
            best_est_total = math.inf
            best_est_pick_wait = 0.0
            any_reachable = False

            ready_wave_backlog = sum(1 for o in pending_wave if o.ready_at is not None)
            active_riders = [
                r for r in riders
                if not r.busy and not (rain and r.template.drops_off_in_rain)
            ]

            for s in range(n_stores):
                s_node = graph.store_nodes[s]
                road_t = t_mat[s_node, ev.node_id]
                if math.isinf(road_t):
                    continue
                any_reachable = True

                # Cold-chain checkout gate: only defer if physically impossible even solo
                if ev.category in ("frozen", "chilled"):
                    cap = (
                        cfg.frozen_exposure_cap_min
                        if ev.category == "frozen"
                        else cfg.chilled_exposure_cap_min
                    )
                    if road_t + ev.est_handover_min > cap:
                        continue

                q_wait = est_store_queue_wait(s, ev.category)
                est_pick_done = q_wait + 2.4

                if active_riders:
                    min_r_t = min(t_mat[r.current_node, s_node] for r in active_riders)
                    rider_wait = min_r_t if not math.isinf(min_r_t) else 3.5
                else:
                    rider_wait = 2.5 + 0.30 * ready_wave_backlog

                est_dep = max(est_pick_done, rider_wait)
                est_tot = est_dep + road_t + ev.est_handover_min + 0.6

                p_stock = 0.98 * (0.85 ** min(5, store_stock_misses[s]))
                stock_pen = (
                    cfg.lambda_stock_risk * (1.0 - p_stock) * cfg.stockout_penalty_min
                )
                score = est_tot + stock_pen

                if score < best_score:
                    best_score = score
                    best_store = s
                    best_est_total = est_tot
                    best_est_pick_wait = est_pick_done

            if best_store is None:
                status = "DEFERRED_HAZARD" if not any_reachable else "DEFERRED_COLD"
                runtimes.append(
                    OrderRuntime(
                        event=ev,
                        assigned_store_id=ev.home_store_id,
                        quoted_eta_min=0.0,
                        deadline_at=ev.created_at,
                        status=status,
                    )
                )
                continue

            # Dynamically calibrated honest checkout ETA reflecting live congestion
            quoted_eta = min(30.0, max(10.0, round(best_est_total * 1.25 + 1.5, 1)))
            ort = OrderRuntime(
                event=ev,
                assigned_store_id=best_store,
                quoted_eta_min=quoted_eta,
                deadline_at=ev.created_at + quoted_eta,
                pred_ready_at=ev.created_at + best_est_pick_wait,
                ready_event=env.event(),
            )
            runtimes.append(ort)
            env.process(pick_order(ort))
            pending_wave.append(ort)

    env.process(checkout_promise_gate())
    env.process(wave_dispatcher())
    env.run(until=cfg.sim_drain_end_min)
    return (
        compute_metrics(runtimes, riders, cfg, wave_solve_times_ms, ledger.total_refusals),
        ledger,
    )


# =============================================================================
# 9. 3-WAY PAIRED BENCHMARK & SENSITIVITY SWEEPS
# =============================================================================
def mean_ci95(values: List[float]) -> Tuple[float, float]:
    clean = [v for v in values if not math.isnan(v)]
    if not clean:
        return math.nan, math.nan
    m = statistics.mean(clean)
    if len(clean) < 2:
        return m, 0.0
    se = statistics.stdev(clean) / math.sqrt(len(clean))
    return m, 1.96 * se


def run_benchmark(
    num_seeds: int, cfg: PolicyConfig, write_files: bool = True
) -> None:
    graph = CityRoadGraph()
    g_unb_runs: List[RunMetrics] = []
    g_blk_runs: List[RunMetrics] = []
    sf_runs: List[RunMetrics] = []
    sample_ledger: Optional[RiderAuditLedger] = None

    for s in range(num_seeds):
        scenario = generate_scenario_events(1000 + s, graph, cfg)
        g_unb = run_greedy(scenario, graph, cfg, block_flooded=False)
        g_blk = run_greedy(scenario, graph, cfg, block_flooded=True)
        sf, ledger = run_surgeflow(scenario, graph, cfg)
        g_unb_runs.append(g_unb)
        g_blk_runs.append(g_blk)
        sf_runs.append(sf)
        if sample_ledger is None and ledger.total_refusals > 0:
            sample_ledger = ledger

    if write_files:
        with open("benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "seed", "policy", "total_orders", "delivered", "deferred_hazard",
                "deferred_cold", "pending_at_end", "p95_c2d_min",
                "on_time_quoted_all_pct", "on_time_15min_all_pct",
                "avg_rider_idle_wait_min", "cold_breach_pct", "mean_detour_km",
                "flooded_route_violations", "refusal_penalties", "p99_solve_ms",
            ])
            for s in range(num_seeds):
                for name, m in (
                    ("greedy_unblocked", g_unb_runs[s]),
                    ("greedy_flood_block", g_blk_runs[s]),
                    ("surgeflow", sf_runs[s]),
                ):
                    writer.writerow([
                        1000 + s, name, m.total_orders,
                        m.status_counts["DELIVERED"],
                        m.status_counts["DEFERRED_HAZARD"],
                        m.status_counts["DEFERRED_COLD"],
                        m.status_counts["PENDING"],
                        round(m.p95_click_to_door_min, 3),
                        round(m.on_time_quoted_all_pct, 2),
                        round(m.on_time_15min_all_pct, 2),
                        round(m.avg_rider_idle_wait_min, 3),
                        round(m.cold_chain_breach_pct, 2),
                        round(m.mean_detour_km, 3),
                        m.flooded_route_violations,
                        m.refusal_penalties_applied,
                        round(m.p99_wave_solve_ms, 2),
                    ])

        if sample_ledger is not None:
            with open("rider_audit_ledger_sample.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "total_refusals_in_seed": sample_ledger.total_refusals,
                        "assertion_failures": sample_ledger.assertion_failures,
                        "sample_events": sample_ledger.events[:15],
                    },
                    f,
                    indent=2,
                )

    print("\n" + "=" * 106)
    print(
        f"SURGEFLOW FAIR 3-WAY BENCHMARK ({num_seeds} seeds | surge={cfg.surge_multiplier:.0f}x | "
        f"v_safe_rain={cfg.v_safe_rain_kmh} km/h | cold_clock=EQUAL)"
    )
    print("=" * 106)

    # [A] Enforced Design Rules (NOT framed as performance results)
    print("\n[A] ENFORCED DESIGN RULES (Runtime Assertions — Policy Guarantees, Not Performance Claims)")
    print(
        f"  Flooded-edge routes planned  : Greedy(Unb)={sum(m.flooded_route_violations for m in g_unb_runs):4d} | "
        f"Greedy(Blk)={sum(m.flooded_route_violations for m in g_blk_runs):4d} | "
        f"SurgeFlow={sum(m.flooded_route_violations for m in sf_runs):4d}"
    )
    print(
        f"  Refusal penalties applied    : Greedy(Unb)={sum(m.refusal_penalties_applied for m in g_unb_runs):4d} | "
        f"Greedy(Blk)={sum(m.refusal_penalties_applied for m in g_blk_runs):4d} | "
        f"SurgeFlow={sum(m.refusal_penalties_applied for m in sf_runs):4d} "
        f"(out of {sum(m.refusal_count for m in sf_runs)} refusals)"
    )
    print(
        f"  Rider fatigue cooldowns taken: SurgeFlow={sum(m.fatigue_cooldowns for m in sf_runs):4d}"
    )

    # [B] Explicit Order Status Counter Breakdown
    print("\n[B] ORDER STATUS BREAKDOWN (Aggregated Across All Seeds)")
    for label, runs in (
        ("Greedy (Unblocked)  ", g_unb_runs),
        ("Greedy + Flood Block", g_blk_runs),
        ("SurgeFlow MVP       ", sf_runs),
    ):
        agg = Counter()
        tot = 0
        for m in runs:
            agg.update(m.status_counts)
            tot += m.total_orders
        parts = ", ".join(f"{k}: {v} ({100.0*v/tot:.1f}%)" for k, v in sorted(agg.items()))
        print(f"  {label} -> {parts}")

    # [C] Operational Outcomes over ALL Incoming Orders
    def fmt_ci(vals: List[float]) -> str:
        m, ci = mean_ci95(vals)
        return f"{m:6.2f} +/- {ci:4.2f}"

    def pct_delta(base_vals: List[float], sf_vals: List[float]) -> str:
        bm, _ = mean_ci95(base_vals)
        sm, _ = mean_ci95(sf_vals)
        if bm == 0 or math.isnan(bm) or math.isnan(sm):
            return "N/A"
        return f"{((sm - bm) / bm) * 100.0:+.1f}%"

    print("\n[C] MEASURED OPERATIONAL OUTCOMES (Mean +/- 95% CI | On-Time Denominator = ALL Orders)")
    print(
        f"{'Metric':<32} | {'Greedy (Unb)':<16} | {'Greedy+Block':<16} | "
        f"{'SurgeFlow MVP':<16} | {'vs Block':>8}"
    )
    print("-" * 106)

    rows = [
        ("Delivered orders (% of ALL)",
         [m.delivered_pct for m in g_unb_runs],
         [m.delivered_pct for m in g_blk_runs],
         [m.delivered_pct for m in sf_runs]),
        ("On-time <= quoted (% of ALL)",
         [m.on_time_quoted_all_pct for m in g_unb_runs],
         [m.on_time_quoted_all_pct for m in g_blk_runs],
         [m.on_time_quoted_all_pct for m in sf_runs]),
        ("On-time <= 15 min (% of ALL)",
         [m.on_time_15min_all_pct for m in g_unb_runs],
         [m.on_time_15min_all_pct for m in g_blk_runs],
         [m.on_time_15min_all_pct for m in sf_runs]),
        ("P95 click-to-door (min)",
         [m.p95_click_to_door_min for m in g_unb_runs],
         [m.p95_click_to_door_min for m in g_blk_runs],
         [m.p95_click_to_door_min for m in sf_runs]),
        ("Avg rider idle wait (min/ord)",
         [m.avg_rider_idle_wait_min for m in g_unb_runs],
         [m.avg_rider_idle_wait_min for m in g_blk_runs],
         [m.avg_rider_idle_wait_min for m in sf_runs]),
        ("Cold-chain breaches (% deliv)",
         [m.cold_chain_breach_pct for m in g_unb_runs],
         [m.cold_chain_breach_pct for m in g_blk_runs],
         [m.cold_chain_breach_pct for m in sf_runs]),
        ("Mean hazard detour (km)",
         [m.mean_detour_km for m in g_unb_runs],
         [m.mean_detour_km for m in g_blk_runs],
         [m.mean_detour_km for m in sf_runs]),
        ("P99 OR-Tools solve (ms)",
         [0.0 for _ in g_unb_runs],
         [0.0 for _ in g_blk_runs],
         [m.p99_wave_solve_ms for m in sf_runs]),
    ]

    for label, u_vals, b_vals, s_vals in rows:
        print(
            f"{label:<32} | {fmt_ci(u_vals):<16} | {fmt_ci(b_vals):<16} | "
            f"{fmt_ci(s_vals):<16} | {pct_delta(b_vals, s_vals):>8}"
        )


def run_sweeps(num_seeds: int, solver_ms: int) -> None:
    # 1. v_safe_rain sensitivity sweep
    speeds = [18.0, 22.0, 26.0]
    v_rows = []
    print("\n" + "=" * 106)
    print(f"SENSITIVITY SWEEP 1: v_safe_rain_kmh in {speeds} ({num_seeds} seeds each)")
    print("=" * 106)
    print(
        f"{'v_safe_rain':<12} | {'Delivered%':<11} | {'OT<=15m ALL%':<13} | "
        f"{'OT<=Quot ALL%':<14} | {'P95 C2D (m)':<12} | {'Cold Breach%':<12}"
    )
    print("-" * 106)

    for spd in speeds:
        cfg = PolicyConfig(v_safe_rain_kmh=spd, solver_time_limit_ms=solver_ms)
        graph = CityRoadGraph()
        runs = [run_surgeflow(generate_scenario_events(1000 + s, graph, cfg), graph, cfg)[0] for s in range(num_seeds)]
        deliv = statistics.mean(m.delivered_pct for m in runs)
        ot15 = statistics.mean(m.on_time_15min_all_pct for m in runs)
        otq = statistics.mean(m.on_time_quoted_all_pct for m in runs)
        p95 = statistics.mean(m.p95_click_to_door_min for m in runs)
        cold = statistics.mean(m.cold_chain_breach_pct for m in runs)
        print(f"{spd:6.1f} km/h  | {deliv:9.2f}% | {ot15:11.2f}% | {otq:12.2f}% | {p95:11.2f} | {cold:10.2f}%")
        v_rows.append([spd, round(deliv, 2), round(ot15, 2), round(otq, 2), round(p95, 2), round(cold, 2)])

    with open("sensitivity_v_safe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["v_safe_rain_kmh", "delivered_pct", "ot_15min_all_pct", "ot_quoted_all_pct", "p95_c2d_min", "cold_breach_pct"])
        w.writerows(v_rows)

    # 2. Surge tier sweep (5x, 10x, 15x, 20x) comparing Greedy+Block vs SurgeFlow
    tiers = [5.0, 10.0, 15.0, 20.0]
    t_rows = []
    print("\n" + "=" * 106)
    print(f"SENSITIVITY SWEEP 2: Surge Multipliers {tiers} ({num_seeds} seeds each | Greedy+Block vs SurgeFlow)")
    print("=" * 106)
    print(
        f"{'Surge':<8} | {'G+Blk OT15%':<12} | {'SF OT15%':<11} | "
        f"{'G+Blk P95(m)':<13} | {'SF P95(m)':<11} | {'G+Blk Cold%':<12} | {'SF Cold%':<10}"
    )
    print("-" * 106)

    for mult in tiers:
        cfg = PolicyConfig(surge_multiplier=mult, solver_time_limit_ms=solver_ms)
        graph = CityRoadGraph()
        gb_runs, sf_runs = [], []
        for s in range(num_seeds):
            scen = generate_scenario_events(1000 + s, graph, cfg)
            gb_runs.append(run_greedy(scen, graph, cfg, block_flooded=True))
            sf_runs.append(run_surgeflow(scen, graph, cfg)[0])

        gb_ot = statistics.mean(m.on_time_15min_all_pct for m in gb_runs)
        sf_ot = statistics.mean(m.on_time_15min_all_pct for m in sf_runs)
        gb_p95 = statistics.mean(m.p95_click_to_door_min for m in gb_runs)
        sf_p95 = statistics.mean(m.p95_click_to_door_min for m in sf_runs)
        gb_c = statistics.mean(m.cold_chain_breach_pct for m in gb_runs)
        sf_c = statistics.mean(m.cold_chain_breach_pct for m in sf_runs)
        print(
            f"{mult:4.0f}x    | {gb_ot:10.2f}% | {sf_ot:9.2f}% | "
            f"{gb_p95:12.2f} | {sf_p95:10.2f} | {gb_c:10.2f}% | {sf_c:8.2f}%"
        )
        t_rows.append([mult, round(gb_ot, 2), round(sf_ot, 2), round(gb_p95, 2), round(sf_p95, 2), round(gb_c, 2), round(sf_c, 2)])

    with open("sensitivity_surge_tiers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["surge_multiplier", "greedy_blk_ot15_all", "sf_ot15_all", "greedy_blk_p95", "sf_p95", "greedy_blk_cold", "sf_cold"])
        w.writerows(t_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="SurgeFlow Fair 3-Way Counterfactual Benchmark")
    parser.add_argument("--seeds", type=int, default=30, help="Paired seeds for main benchmark (default: 30)")
    parser.add_argument("--solver-ms", type=int, default=45, help="OR-Tools wave time limit in ms (default: 45)")
    parser.add_argument("--skip-sweeps", action="store_true", help="Skip v_safe and 5x-20x sensitivity sweeps")
    args = parser.parse_args()

    cfg = PolicyConfig(solver_time_limit_ms=args.solver_ms)
    run_benchmark(args.seeds, cfg, write_files=True)
    if not args.skip_sweeps:
        run_sweeps(min(args.seeds, 10), args.solver_ms)
    print("\nSaved: benchmark_results.csv, rider_audit_ledger_sample.json" + ("" if args.skip_sweeps else ", sensitivity_v_safe.csv, sensitivity_surge_tiers.csv"))


if __name__ == "__main__":
    main()
