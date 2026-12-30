"""
build_andheri_data.py — Real-Data Ingestion & Calibration Builder for SurgeFlow

Fetches and caches locally inside ./data_andheri/:
  1. Real OSM drivable street network of Andheri West, Mumbai (osmnx)
  2. Real OSM residential/apartment building footprints -> high-rise vs low-rise drops
  3. Real Mumbai monsoon hourly rainfall for 2025-07-25 (Open-Meteo Historical API)
  4. Real Mumbai waterlogging hotspots + pre-computed XGBoost risk grid from
     ./external_urban_flood_ml/docs/web/mumbai/ (grid.json, meta.json, hotspots.geojson)
     + documented July 25, 2025 Andheri Subway closure (19.1242, 72.8472)
  5. Real grocery basket item-count & frozen/chilled/ambient mix from ./raw_instacart/

Outputs:
  - data_andheri/andheri_roads.graphml
  - data_andheri/andheri_bundle.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import requests
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

OUT_DIR = Path("data_andheri")
OUT_DIR.mkdir(exist_ok=True)

CENTER_LAT = 19.1334
CENTER_LON = 72.8367
RADIUS_M = 2300

BAND_SCORE = {"low": 0.25, "moderate": 0.50, "high": 0.75, "severe": 1.00}

DOCUMENTED_ANDHERI_SUBWAY = {
    "name": "Andheri Subway (Documented Jul 25, 2025 Closure)",
    "lat": 19.1242,
    "lon": 72.8472,
    "radius_m": 220.0,
    "source": "Free Press Journal (2025-07-25) / BMC Advisory",
}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# =============================================================================
# 1. REAL OPENSTREETMAP ROAD GRAPH (Andheri West, Mumbai)
# =============================================================================
def fetch_andheri_roads() -> nx.MultiDiGraph:
    graph_path = OUT_DIR / "andheri_roads.graphml"
    if graph_path.exists():
        print(f"[1/5] Loading cached OSM road graph from {graph_path}")
        return ox.load_graphml(graph_path)

    print(f"[1/5] Downloading real OpenStreetMap roads around Andheri West ({RADIUS_M}m radius)...")
    G = ox.graph_from_point(
        (CENTER_LAT, CENTER_LON),
        dist=RADIUS_M,
        network_type="drive",
        simplify=True,
    )
    G = ox.truncate.largest_component(G, strongly=True)
    ox.save_graphml(G, graph_path)
    print(f"      Saved {G.number_of_nodes()} intersections, {G.number_of_edges()} road segments.")
    return G


# =============================================================================
# 2. REAL OSM BUILDING FOOTPRINTS
# =============================================================================
def fetch_andheri_buildings(G: nx.MultiDiGraph) -> List[Dict[str, Any]]:
    cache_path = OUT_DIR / "andheri_drop_nodes.json"
    if cache_path.exists():
        print(f"[2/5] Loading cached OSM building drop points from {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print("[2/5] Downloading real OSM building footprints for Andheri West...")
    gdf = ox.features_from_point(
        (CENTER_LAT, CENTER_LON),
        tags={"building": True},
        dist=RADIUS_M,
    )

    centroids_lat, centroids_lon, is_highrise_flags = [], [], []
    highrise_tags = {"apartments", "residential", "dormitory", "condominium", "tower"}

    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        pt = geom.centroid
        btag = str(row.get("building", "")).lower()
        levels_raw = row.get("building:levels", None)
        levels = 0
        try:
            if pd.notna(levels_raw):
                levels = int(float(str(levels_raw).split(";")[0]))
        except ValueError:
            levels = 0

        is_hr = (btag in highrise_tags) or (levels >= 4)
        centroids_lat.append(float(pt.y))
        centroids_lon.append(float(pt.x))
        is_highrise_flags.append(bool(is_hr))

    nearest_nodes = ox.distance.nearest_nodes(G, X=centroids_lon, Y=centroids_lat)
    node_stats: Dict[int, Dict[str, Any]] = {}
    for nid, hr in zip(nearest_nodes, is_highrise_flags):
        nid_int = int(nid)
        if nid_int not in node_stats:
            node_stats[nid_int] = {
                "osm_node": nid_int,
                "lat": float(G.nodes[nid_int]["y"]),
                "lon": float(G.nodes[nid_int]["x"]),
                "building_count": 0,
                "highrise_count": 0,
            }
        node_stats[nid_int]["building_count"] += 1
        if hr:
            node_stats[nid_int]["highrise_count"] += 1

    drop_nodes = []
    for st in node_stats.values():
        st["highrise_prob"] = round(st["highrise_count"] / st["building_count"], 3)
        drop_nodes.append(st)

    cache_path.write_text(json.dumps(drop_nodes, indent=2), encoding="utf-8")
    total_b = sum(d["building_count"] for d in drop_nodes)
    hr_b = sum(d["highrise_count"] for d in drop_nodes)
    print(
        f"      Mapped {total_b} real OSM buildings onto {len(drop_nodes)} road nodes "
        f"({100.0 * hr_b / max(1, total_b):.1f}% tagged apartments/levels>=4)."
    )
    return drop_nodes


# =============================================================================
# 3. REAL MUMBAI MONSOON RAINFALL (Open-Meteo)
# =============================================================================
def fetch_openmeteo_storm() -> Dict[str, Any]:
    cache_path = OUT_DIR / "openmeteo_mumbai_2025_07_25.json"
    if cache_path.exists():
        print(f"[3/5] Loading cached Open-Meteo rainfall from {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print("[3/5] Fetching real hourly rainfall for Andheri West (2025-07-25) from Open-Meteo...")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": CENTER_LAT,
        "longitude": CENTER_LON,
        "start_date": "2025-07-24",
        "end_date": "2025-07-26",
        "hourly": "rain,precipitation,temperature_2m,relative_humidity_2m",
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# =============================================================================
# 4. REAL MUMBAI HOTSPOTS + XGBOOST GRID (urban-flood-ml/docs/web/mumbai)
# =============================================================================
def load_mumbai_flood_assets() -> Tuple[List[Dict[str, Any]], Optional[cKDTree], List[float], List[str], List[Any], Dict[str, Any]]:
    web_dir = Path("external_urban_flood_ml/docs/web/mumbai")
    hotspots: List[Dict[str, Any]] = [DOCUMENTED_ANDHERI_SUBWAY]
    meta: Dict[str, Any] = {}

    meta_path = web_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    hs_path = web_dir / "hotspots.geojson"
    if hs_path.exists():
        gj = json.loads(hs_path.read_text(encoding="utf-8"))
        for feat in gj.get("features", []):
            geom = feat.get("geometry", {})
            props = feat.get("properties", {})
            coords = geom.get("coordinates", [])
            if geom.get("type") == "Point" and len(coords) >= 2:
                lon, lat = float(coords[0]), float(coords[1])
                hotspots.append({
                    "name": str(props.get("name", props.get("title", "Mumbai Hotspot"))),
                    "lat": lat,
                    "lon": lon,
                    "radius_m": 200.0,
                    "source": "urban-flood-ml/docs/web/mumbai/hotspots.geojson",
                })

    # Parse web/mumbai/grid.json flexibly for KD-Tree lookup
    grid_path = web_dir / "grid.json"
    tree: Optional[cKDTree] = None
    scores: List[float] = []
    bands: List[str] = []
    tops: List[Any] = []
    if grid_path.exists():
        gdata = json.loads(grid_path.read_text(encoding="utf-8"))
        cells = gdata.get("cells", gdata if isinstance(gdata, list) else [])
        bounds = meta.get("bounds", {"west": 72.78, "east": 73.10, "south": 18.88, "north": 19.32})

        pts, vals = [], []
        unknown_band_count = 0
        for c in cells:
            if not isinstance(c, dict):
                continue
            lat = c.get("lat", c.get("latitude"))
            lon = c.get("lng", c.get("lon", c.get("longitude")))
            if lat is None or lon is None:
                # Fallback if row/col indices are stored
                r = c.get("r", c.get("row"))
                col = c.get("c", c.get("col"))
                nrows = c.get("nrows", 22)
                ncols = c.get("ncols", 22)
                if r is not None and col is not None:
                    lat = bounds["south"] + (float(r) + 0.5) / nrows * (bounds["north"] - bounds["south"])
                    lon = bounds["west"] + (float(col) + 0.5) / ncols * (bounds["east"] - bounds["west"])
            if lat is None or lon is None:
                continue

            band = str(c.get("band", "low")).lower()
            if "band" not in c or band not in BAND_SCORE:
                unknown_band_count += 1
                band = "low"
            pts.append([float(lat), float(lon)])
            vals.append(BAND_SCORE[band])
            bands.append(band)
            tops.append(c.get("top"))

        if pts:
            tree = cKDTree(np.array(pts, dtype=np.float64))
            scores = vals
            if unknown_band_count:
                print(f"[4/5] WARNING: {unknown_band_count:,} of {len(pts):,} cells have a missing or unrecognized 'band'; treated as 'low'.")
            print(f"[4/5] Indexed {len(pts):,} XGBoost grid cells from docs/web/mumbai/grid.json.")
        else:
            print("[4/5] WARNING: grid.json cells had unrecognized coordinate keys; using hotspots only.")

    in_area = [
        h for h in hotspots
        if haversine_m(CENTER_LAT, CENTER_LON, h["lat"], h["lon"]) <= (RADIUS_M + 400)
    ]
    deduped: List[Dict[str, Any]] = []
    for h in in_area:
        if not any(haversine_m(h["lat"], h["lon"], d["lat"], d["lon"]) < 50.0 for d in deduped):
            deduped.append(h)

    print(f"      Active hotspots near Andheri West: {len(deduped)} (total Mumbai geojson: {len(hotspots)-1})")
    return deduped, tree, scores, bands, tops, meta


# =============================================================================
# 5. REAL GROCERY BASKET DISTRIBUTION (Instacart)
# =============================================================================
def extract_instacart_baskets() -> Dict[str, Any]:
    raw_dir = Path("raw_instacart")
    req_files = [
        raw_dir / "departments.csv",
        raw_dir / "products.csv",
        raw_dir / "order_products__train.csv",
    ]
    if not all(p.exists() for p in req_files):
        print("[5/5] WARNING: raw_instacart CSVs missing; using provisional basket mix.")
        return {
            "source": "PROVISIONAL_ADD_INSTACART_CSVS",
            "orders_analyzed": 0,
            "frozen_basket_share": 0.28,
            "chilled_only_basket_share": 0.42,
            "ambient_only_basket_share": 0.30,
            "qcom_basket_item_counts": [1, 2, 3, 4, 5, 6, 7, 8],
            "qcom_basket_item_probs": [0.10, 0.14, 0.16, 0.16, 0.14, 0.12, 0.10, 0.08],
        }

    print("[5/5] Computing real grocery basket composition from Instacart...")
    depts = pd.read_csv(raw_dir / "departments.csv")
    prods = pd.read_csv(raw_dir / "products.csv")[["product_id", "department_id"]]
    ord_p = pd.read_csv(raw_dir / "order_products__train.csv")[["order_id", "product_id"]]

    merged = ord_p.merge(prods, on="product_id", how="left").merge(depts, on="department_id", how="left")
    merged["is_frozen"] = merged["department"].eq("frozen")
    merged["is_chilled"] = merged["department"].isin(["dairy eggs", "meat seafood", "deli"])

    agg = merged.groupby("order_id").agg(
        item_count=("product_id", "count"),
        has_frozen=("is_frozen", "any"),
        has_chilled=("is_chilled", "any"),
    )
    qcom = agg[agg["item_count"] <= 12]
    hist = qcom["item_count"].value_counts(normalize=True).sort_index()

    profile = {
        "source": "Instacart Open Dataset (order_products__train.csv, <=12-item top-up baskets)",
        "total_orders_in_file": int(len(agg)),
        "orders_analyzed": int(len(qcom)),
        "mean_items_qcom": round(float(qcom["item_count"].mean()), 2),
        "frozen_basket_share": round(float(qcom["has_frozen"].mean()), 4),
        "chilled_only_basket_share": round(float((~qcom["has_frozen"] & qcom["has_chilled"]).mean()), 4),
        "ambient_only_basket_share": round(float((~qcom["has_frozen"] & ~qcom["has_chilled"]).mean()), 4),
        "qcom_basket_item_counts": [int(k) for k in hist.index.tolist()],
        "qcom_basket_item_probs": [round(float(v), 5) for v in hist.values.tolist()],
    }
    print(
        f"      Analyzed {profile['orders_analyzed']:,} baskets: mean={profile['mean_items_qcom']} items, "
        f"frozen={100*profile['frozen_basket_share']:.1f}%, chilled={100*profile['chilled_only_basket_share']:.1f}%."
    )
    return profile


def select_five_dark_stores(G: nx.MultiDiGraph, drop_nodes: List[Dict[str, Any]],
                            hotspots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    coords = np.array([[d["lat"], d["lon"]] for d in drop_nodes])
    weights = np.array([d["building_count"] for d in drop_nodes], dtype=np.float64)
    km = KMeans(n_clusters=5, random_state=42, n_init=10).fit(coords, sample_weight=weights)

    stores = []
    for idx, (clat, clon) in enumerate(km.cluster_centers_):
        nid = int(ox.distance.nearest_nodes(G, X=float(clon), Y=float(clat)))

        def dry(n):  # 100 m margin outside every hotspot
            return all(haversine_m(G.nodes[n]["y"], G.nodes[n]["x"], h["lat"], h["lon"])
                       > h["radius_m"] + 100.0 for h in hotspots)

        if not dry(nid):
            nid = int(min((n for n in G.nodes if dry(n)),
                          key=lambda n: haversine_m(G.nodes[n]["y"], G.nodes[n]["x"], clat, clon)))
        stores.append({
            "store_id": idx,
            "name": f"Andheri-West-DS-{idx + 1}",
            "osm_node": nid,
            "lat": float(G.nodes[nid]["y"]),
            "lon": float(G.nodes[nid]["x"]),
        })
    return stores


def main() -> None:
    G = fetch_andheri_roads()
    drop_nodes = fetch_andheri_buildings(G)
    weather = fetch_openmeteo_storm()
    hotspots, tree, scores, bands, tops, meta = load_mumbai_flood_assets()
    baskets = extract_instacart_baskets()
    stores = select_five_dark_stores(G, drop_nodes, hotspots)

    # Sample XGBoost grid scores onto OSM edge midpoints
    edge_mids = []
    edge_meta = []
    for u, v, k, data in G.edges(keys=True, data=True):
        mid_lat = 0.5 * (G.nodes[u]["y"] + G.nodes[v]["y"])
        mid_lon = 0.5 * (G.nodes[u]["x"] + G.nodes[v]["x"])
        edge_mids.append([mid_lat, mid_lon])
        edge_meta.append((int(u), int(v), round(float(data.get("length", 50.0)), 2), mid_lat, mid_lon))

    nearest_scores = None
    if tree is not None and len(bands) > 0:
        _, idxs = tree.query(np.array(edge_mids, dtype=np.float64), k=1)
        nearest_scores = np.array([scores[int(i)] for i in idxs], dtype=np.float64)
        edge_bands = [bands[int(i)] for i in idxs]
        edge_tops = [tops[int(i)] for i in idxs]
        p75 = float(np.percentile(nearest_scores, 75))
        p90 = float(np.percentile(nearest_scores, 90))
    else:
        edge_bands = ["low"] * len(edge_meta)
        edge_tops = [None] * len(edge_meta)
        p75, p90 = 0.75, 1.00

    flood_edge_count = 0
    edge_records = []
    for idx, (u, v, length_m, mid_lat, mid_lon) in enumerate(edge_meta):
        ml_risk = float(nearest_scores[idx]) if nearest_scores is not None else 0.25
        band = edge_bands[idx]
        near_hotspot = any(
            haversine_m(mid_lat, mid_lon, h["lat"], h["lon"]) <= h["radius_m"]
            for h in hotspots
        )
        # "severe" band in the urban-flood-ml grid, or a documented hotspot
        is_flood_prone = bool(near_hotspot or (band == "severe"))
        if is_flood_prone:
            flood_edge_count += 1
        edge_records.append({
            "u": u,
            "v": v,
            "length_m": length_m,
            "ml_band": band,
            "ml_risk": round(ml_risk, 2),
            "ml_top": edge_tops[idx],
            "flood_prone": is_flood_prone,
        })

    # Calibration check vs Zepto 1.40 km Andheri West average
    store_dists = [nx.single_source_dijkstra_path_length(G, st["osm_node"], weight="length") for st in stores]
    weighted_dists_km, weights, detour_ratios = [], [], []
    for d in drop_nodes:
        nid = d["osm_node"]
        best_m = min(sd.get(nid, math.inf) for sd in store_dists)
        if math.isfinite(best_m) and best_m > 50.0:
            weighted_dists_km.append(best_m / 1000.0)
            weights.append(d["building_count"])
            best_s = min(range(len(stores)), key=lambda i: store_dists[i].get(nid, math.inf))
            straight_m = haversine_m(stores[best_s]["lat"], stores[best_s]["lon"], d["lat"], d["lon"])
            if straight_m > 100.0:
                detour_ratios.append(best_m / straight_m)

    mean_road_km = float(np.average(weighted_dists_km, weights=weights))
    mean_detour = float(np.mean(detour_ratios))

    bundle = {
        "area": "Andheri West, Mumbai",
        "center": {"lat": CENTER_LAT, "lon": CENTER_LON, "radius_m": RADIUS_M},
        "stores": stores,
        "hotspots": hotspots,
        "flood_ml_meta": {
            "surface": meta.get("surface", "street-waterlogging susceptibility"),
            "p75_threshold": round(p75, 4),
            "p90_threshold": round(p90, 4),
            "caveats": meta.get("caveats", []),
        },
        "flood_prone_edge_count": flood_edge_count,
        "total_edge_count": len(edge_records),
        "edges": edge_records,
        "drop_nodes": drop_nodes,
        "baskets": baskets,
        "weather_2025_07_25": weather["hourly"],
        "calibration_summary": {
            "osm_mean_store_to_drop_km": round(mean_road_km, 3),
            "zepto_andheri_west_reported_km": 1.40,
            "osm_mean_road_detour_factor": round(mean_detour, 3),
            "implied_ride_min_at_blinkit_16kmh": round((mean_road_km / 16.0) * 60.0, 2),
            "zepto_network_median_c2d_min": 12.35,
        },
    }

    bundle_path = OUT_DIR / "andheri_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("ANDHERI WEST REAL-DATA CALIBRATION SUMMARY")
    print("=" * 78)
    print(f"  OSM Road Network           : {G.number_of_nodes()} nodes, {len(edge_records)} edges ({flood_edge_count} flood-prone)")
    print(f"  XGBoost Risk Quantiles     : p75={p75:.3f}, p90={p90:.3f}")
    print(f"  Building-Weighted Avg Dist : {mean_road_km:.2f} km   (Zepto Andheri West filing: 1.40 km)")
    print(f"  Measured OSM Detour Factor : {mean_detour:.2f}x")
    print(f"  Ride Time @ 16 km/h        : {(mean_road_km / 16.0) * 60.0:.2f} min  (Blinkit 2025 disclosed avg speed)")
    print(f"  Saved offline bundle       : {bundle_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()