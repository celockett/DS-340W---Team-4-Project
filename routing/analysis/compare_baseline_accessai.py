
import csv
import sys
from pathlib import Path
from itertools import permutations
import heapq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from routing.algorithms.dijkstra_dinov2_reduced_both import (
    load_graph, dijkstra_dinov2
)

PROFILES = [
    ("Walking cane", True),
    ("Walking cane", False),
    ("Walker", False),
    ("Mobility scooter", False),
    ("Manual wheelchair", False),
    ("Motorized wheelchair", False),
]

CATEGORIES = [
    "brick_cobblestone", "bumpy", "cracks",
    "height_difference", "sand_gravel",
    "uneven_slanted", "very_broken"
]


def shortest_route(graph, start, end, allow_stairs):
    distances = {node: float("inf") for node in graph}
    distances[start] = 0
    previous = {}
    queue = [(0, start)]

    while queue:
        distance, node = heapq.heappop(queue)

        if node == end:
            break
        if distance > distances[node]:
            continue

        for neighbor, edge in graph.get(node, []):
            if edge["stairs"].lower() in ("yes", "true", "1") and not allow_stairs:
                continue

            new_distance = distance + edge["distance"]

            if new_distance < distances.get(neighbor, float("inf")):
                distances[neighbor] = new_distance
                previous[neighbor] = (node, edge)
                heapq.heappush(queue, (new_distance, neighbor))

    if distances.get(end, float("inf")) == float("inf"):
        return None

    segments = []
    node = end
    while node != start:
        node, edge = previous[node]
        segments.append(edge)

    segments.reverse()
    return segments


def route_metrics(segments):
    distance = sum(edge["distance"] for edge in segments)
    exposure = sum(
        edge["distance"] * sum(
            edge.get(f"{category}_score", 0)
            for category in CATEGORIES
        )
        for edge in segments
    )

    return distance, exposure / distance if distance else 0


def main():
    graph = load_graph()

    with open(ROOT / "data/entrances.csv", newline="") as f:
        entrances = list(csv.DictReader(f))

    with open(ROOT / "data/nodes.csv", newline="") as f:
        nodes = list(csv.DictReader(f))

    entrance_nodes = {
        row["entrance_id"]: row["node_id"]
        for row in nodes
        if row["node_type"].lower() == "entrance"
        and row["entrance_id"].upper() != "N/A"
    }

    valid = [
        e for e in entrances
        if e["entrance_id"] in entrance_nodes
    ]

    results = []

    for profile, use_stairs in PROFILES:
        allow_stairs = profile == "Walking cane" and use_stairs

        for start, end in permutations(valid, 2):
            a = entrance_nodes[start["entrance_id"]]
            b = entrance_nodes[end["entrance_id"]]

            baseline = shortest_route(graph, a, b, allow_stairs)
            accessai = dijkstra_dinov2(
                graph, a, b, profile, use_stairs
            )

            if baseline is None or accessai is None:
                continue

            baseline_distance, baseline_exposure = route_metrics(baseline)
            accessai_distance = accessai["distance_m"]

            accessai_edges = [
                next(
                    edge for neighbors in graph.values()
                    for _, edge in neighbors
                    if edge["segment_id"] == segment
                )
                for segment in accessai["segments"]
            ]

            _, accessai_exposure = route_metrics(accessai_edges)

            results.append({
                "profile": profile,
                "stairs_allowed": allow_stairs,
                "origin": start["entrance_id"],
                "destination": end["entrance_id"],
                "baseline_distance": round(baseline_distance, 2),
                "accessai_distance": round(accessai_distance, 2),
                "distance_overhead_percent": round(
                    (accessai_distance - baseline_distance)
                    / baseline_distance * 100, 2
                ) if baseline_distance else 0,
                "baseline_condition_exposure": round(baseline_exposure, 6),
                "accessai_condition_exposure": round(accessai_exposure, 6),
                "route_changed": set(
                    edge["segment_id"] for edge in baseline
                ) != set(accessai["segments"]),
            })

    output = ROOT / "results/baseline_accessai_comparison.csv"

    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Comparisons saved: {len(results)}")
    print(output)


if __name__ == "__main__":
    main()
