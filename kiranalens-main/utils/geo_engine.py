"""
utils/geo_engine.py
Geo-Spatial Intelligence for KiranaLens.
Extracts footfall proxies, catchment density, competition,
and POI signals from GPS coordinates using free APIs.
"""

import math
import random
import requests
import json
from typing import Optional


# ── Overpass API endpoint ──────────────────────────────────────────────────────
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# POI categories that drive footfall
HIGH_FOOTFALL_TAGS = {
    "amenity": ["school", "college", "university", "hospital", "clinic",
                "bus_station", "marketplace", "place_of_worship"],
    "shop":    ["supermarket", "convenience", "mall"],
    "railway": ["station", "halt"],
    "public_transport": ["station", "stop_position"],
}

COMPETITOR_TAGS = {
    "shop": ["convenience", "general", "kirana", "grocery", "supermarket"],
    "amenity": ["marketplace"],
}

ROAD_SCORE = {
    "motorway": 1.0, "trunk": 0.95, "primary": 0.9,
    "secondary": 0.75, "tertiary": 0.6, "residential": 0.4,
    "service": 0.25, "unclassified": 0.35,
}


def haversine(lat1, lon1, lat2, lon2) -> float:
    """Distance in metres between two lat/lon points."""
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return 2 * R * math.asin(math.sqrt(a))


def _bbox(lat: float, lon: float, radius_m: int) -> str:
    """Bounding box string for Overpass API query."""
    deg = radius_m / 111320.0
    return f"{lat-deg},{lon-deg},{lat+deg},{lon+deg}"


def query_overpass(lat: float, lon: float, radius: int, tags: dict) -> list:
    """Generic Overpass QL query for given tags within radius."""
    bbox = _bbox(lat, lon, radius)
    conditions = []
    for key, values in tags.items():
        for val in values:
            conditions.append(
                f'node["{key}"="{val}"]({bbox});\n'
                f'way["{key}"="{val}"]({bbox});'
            )
    query = f"""
[out:json][timeout:10];
(
  {''.join(conditions)}
);
out center;
"""
    try:
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=12)
        if resp.status_code == 200:
            return resp.json().get("elements", [])
    except Exception:
        pass
    return []


def get_catchment_population(lat: float, lon: float, radius_m: int = 500) -> dict:
    """
    Estimate catchment population.
    Uses residential building density from OSM as proxy.
    India avg: ~25 people per residential building.
    """
    bbox = _bbox(lat, lon, radius_m)
    query = f"""
[out:json][timeout:10];
(
  way["building"="residential"]({bbox});
  way["building"="apartments"]({bbox});
  node["place"="neighbourhood"]({bbox});
);
out count;
"""
    building_count = 0
    try:
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=12)
        if resp.status_code == 200:
            data = resp.json()
            building_count = data.get("elements", [{}])[0].get("tags", {}).get("total", 0)
            if isinstance(building_count, str):
                building_count = int(building_count)
    except Exception:
        pass

    # Fallback: estimate from radius (urban India ~8000/km²)
    if building_count == 0:
        area_km2 = math.pi * (radius_m / 1000) ** 2
        building_count = int(area_km2 * 320)  # ~320 buildings/km² urban India

    population_estimate = building_count * 25  # avg 25 people/building

    return {
        "building_count": building_count,
        "population_estimate": population_estimate,
        "radius_m": radius_m,
        "density_label": _pop_label(population_estimate),
    }


def _pop_label(pop: int) -> str:
    if pop > 20000: return "Very High Density"
    if pop > 10000: return "High Density"
    if pop > 5000:  return "Medium Density"
    if pop > 2000:  return "Low-Medium Density"
    return "Low Density"


def get_pois(lat: float, lon: float, radius_m: int = 500) -> dict:
    """Get high-footfall POIs near the store."""
    elements = query_overpass(lat, lon, radius_m, HIGH_FOOTFALL_TAGS)

    # Categorise by type
    pois = []
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name", "Unnamed")
        amenity = tags.get("amenity") or tags.get("shop") or tags.get("railway", "")
        pois.append({"name": name, "type": amenity})

    schools     = sum(1 for p in pois if p["type"] in ["school","college","university"])
    hospitals   = sum(1 for p in pois if p["type"] in ["hospital","clinic"])
    transit     = sum(1 for p in pois if p["type"] in ["bus_station","station","halt"])
    markets     = sum(1 for p in pois if p["type"] in ["marketplace","supermarket","mall"])
    worship     = sum(1 for p in pois if p["type"] == "place_of_worship")

    # Footfall score: weighted sum
    footfall_score = min(1.0, (
        schools   * 0.20 +
        hospitals * 0.15 +
        transit   * 0.25 +
        markets   * 0.15 +
        worship   * 0.10 +
        len(pois) * 0.02
    ))

    return {
        "total_pois": len(pois),
        "breakdown": {
            "Schools/Colleges": schools,
            "Hospitals/Clinics": hospitals,
            "Transit Hubs": transit,
            "Markets/Malls": markets,
            "Places of Worship": worship,
        },
        "footfall_score": round(footfall_score, 3),
        "top_pois": pois[:5],
        "footfall_label": _footfall_label(footfall_score),
    }


def _footfall_label(score: float) -> str:
    if score >= 0.7: return "Very High — excellent customer flow"
    if score >= 0.5: return "High — good footfall potential"
    if score >= 0.3: return "Medium — moderate foot traffic"
    return "Low — limited walk-in customers"


def get_competition(lat: float, lon: float, radius_m: int = 300) -> dict:
    """Count competitor kirana stores within radius."""
    elements = query_overpass(lat, lon, radius_m, COMPETITOR_TAGS)
    count = len(elements)

    # Competition scoring: 2-5 stores = healthy demand signal
    # <2 = potential monopoly (good) or no demand (bad)
    # >8 = margin compression
    if count == 0:
        score, label = 0.5, "No visible competition — monopoly zone or low demand area"
    elif count <= 3:
        score, label = 0.8, "Light competition — strong positioning, good demand signal"
    elif count <= 6:
        score, label = 0.6, "Moderate competition — healthy market, some margin pressure"
    elif count <= 10:
        score, label = 0.4, "High competition — significant margin compression likely"
    else:
        score, label = 0.2, "Very high competition — saturated market, low profitability"

    names = [el.get("tags", {}).get("name", "Unnamed store") for el in elements[:5]]

    return {
        "count": count,
        "score": round(score, 3),
        "label": label,
        "nearby_stores": names,
        "radius_m": radius_m,
    }


def get_road_type(lat: float, lon: float) -> dict:
    """Get nearest road type to estimate pedestrian traffic."""
    bbox = _bbox(lat, lon, 100)
    query = f"""
[out:json][timeout:8];
way["highway"]({bbox});
out tags;
"""
    try:
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=10)
        if resp.status_code == 200:
            elements = resp.json().get("elements", [])
            if elements:
                highway = elements[0].get("tags", {}).get("highway", "residential")
                score = ROAD_SCORE.get(highway, 0.35)
                return {
                    "type": highway,
                    "score": round(score, 3),
                    "label": _road_label(highway),
                }
    except Exception:
        pass

    return {"type": "residential", "score": 0.4, "label": "Residential street"}


def _road_label(rtype: str) -> str:
    labels = {
        "motorway": "Highway — very high vehicle traffic",
        "trunk": "Trunk road — major arterial",
        "primary": "Primary road — main commercial corridor",
        "secondary": "Secondary road — good pedestrian flow",
        "tertiary": "Tertiary road — moderate traffic",
        "residential": "Residential street — local catchment only",
        "service": "Service lane — low foot traffic",
    }
    return labels.get(rtype, "Unknown road type")


def get_area_mix(lat: float, lon: float, radius_m: int = 400) -> dict:
    """Estimate residential vs commercial area mix."""
    bbox = _bbox(lat, lon, radius_m)
    query = f"""
[out:json][timeout:10];
(
  way["landuse"="residential"]({bbox});
  way["landuse"="commercial"]({bbox});
  way["landuse"="retail"]({bbox});
  way["landuse"="industrial"]({bbox});
);
out tags;
"""
    res = com = ind = 0
    try:
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=12)
        if resp.status_code == 200:
            for el in resp.json().get("elements", []):
                lu = el.get("tags", {}).get("landuse", "")
                if lu == "residential": res += 1
                elif lu in ["commercial", "retail"]: com += 1
                elif lu == "industrial": ind += 1
    except Exception:
        pass

    total = max(res + com + ind, 1)
    res_pct = int(res / total * 100)
    com_pct = int(com / total * 100)

    # If no data, use default urban India mix
    if total == 1:
        res_pct, com_pct = 65, 35

    # Commercial area = higher spending power per transaction
    spending_modifier = 1.0 + (com_pct / 100) * 0.4

    return {
        "residential_pct": res_pct,
        "commercial_pct": com_pct,
        "industrial_pct": max(0, 100 - res_pct - com_pct),
        "spending_modifier": round(spending_modifier, 2),
        "label": f"{res_pct}% Residential / {com_pct}% Commercial",
    }


def run_geo_pipeline(lat: float, lon: float) -> dict:
    """
    Master geo pipeline. Takes GPS coordinates.
    Returns complete geo feature vector.
    """
    import streamlit as st

    with st.spinner("Querying OpenStreetMap..."):
        catchment = get_catchment_population(lat, lon, radius_m=500)

    with st.spinner("Finding nearby POIs..."):
        pois = get_pois(lat, lon, radius_m=500)

    with st.spinner("Mapping competition density..."):
        competition = get_competition(lat, lon, radius_m=300)

    with st.spinner("Analysing road type..."):
        road = get_road_type(lat, lon)

    with st.spinner("Checking area land use..."):
        area_mix = get_area_mix(lat, lon, radius_m=400)

    # Composite geo score
    geo_score = (
        pois["footfall_score"] * 0.35 +
        competition["score"] * 0.25 +
        road["score"] * 0.20 +
        min(catchment["population_estimate"] / 20000, 1.0) * 0.20
    )

    return {
        "lat": lat,
        "lon": lon,
        "catchment": catchment,
        "pois": pois,
        "competition": competition,
        "road": road,
        "area_mix": area_mix,
        "geo_score": round(geo_score, 3),
        "geo_label": _geo_label(geo_score),
    }


def _geo_label(score: float) -> str:
    if score >= 0.7: return "Excellent location — prime footfall zone"
    if score >= 0.5: return "Good location — solid customer potential"
    if score >= 0.35: return "Average location — moderate potential"
    return "Weak location — limited organic footfall"


def get_mock_geo(lat: float, lon: float) -> dict:
    """
    Demo-mode geo data when offline.
    Returns realistic mock values for presentation.
    """
    random.seed(int(abs(lat * lon * 1000)) % 9999)

    pop = random.randint(8000, 18000)
    poi_count = random.randint(3, 12)
    comp_count = random.randint(1, 7)
    road_types = ["primary", "secondary", "tertiary", "residential"]
    road = random.choice(road_types)

    footfall = min(1.0, poi_count * 0.07 + random.uniform(0.1, 0.3))
    comp_score = 0.8 if comp_count <= 3 else (0.5 if comp_count <= 6 else 0.3)

    geo_score = (
        footfall * 0.35 +
        comp_score * 0.25 +
        ROAD_SCORE.get(road, 0.4) * 0.20 +
        min(pop / 20000, 1.0) * 0.20
    )

    return {
        "lat": lat, "lon": lon,
        "catchment": {
            "population_estimate": pop,
            "building_count": pop // 25,
            "radius_m": 500,
            "density_label": _pop_label(pop),
        },
        "pois": {
            "total_pois": poi_count,
            "breakdown": {
                "Schools/Colleges": random.randint(0, 3),
                "Hospitals/Clinics": random.randint(0, 2),
                "Transit Hubs": random.randint(0, 2),
                "Markets/Malls": random.randint(0, 2),
                "Places of Worship": random.randint(0, 3),
            },
            "footfall_score": round(footfall, 3),
            "top_pois": [],
            "footfall_label": _footfall_label(footfall),
        },
        "competition": {
            "count": comp_count,
            "score": round(comp_score, 3),
            "label": f"{comp_count} competitors within 300m",
            "nearby_stores": [],
            "radius_m": 300,
        },
        "road": {
            "type": road,
            "score": round(ROAD_SCORE.get(road, 0.4), 3),
            "label": _road_label(road),
        },
        "area_mix": {
            "residential_pct": random.randint(50, 75),
            "commercial_pct": random.randint(20, 40),
            "industrial_pct": 5,
            "spending_modifier": round(random.uniform(1.1, 1.4), 2),
            "label": "Mixed residential-commercial",
        },
        "geo_score": round(geo_score, 3),
        "geo_label": _geo_label(geo_score),
        "mock": True,
    }
