from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>URL Graph</title>
  <script type="text/javascript" src="https://unpkg.com/vis-network@9.1.2/dist/vis-network.min.js"></script>
  <link href="https://unpkg.com/vis-network@9.1.2/dist/vis-network.min.css" rel="stylesheet" type="text/css" />
  <style>
    body {{ margin: 0; padding: 0; font-family: sans-serif; }}
    #network {{ width: 100vw; height: 100vh; border: 1px solid #ddd; }}
  </style>
</head>
<body>
  <div id="network"></div>
  <script>
    const nodes = new vis.DataSet({nodes_json});
    const edges = new vis.DataSet({edges_json});
    const container = document.getElementById('network');
    const data = {{ nodes, edges }};
    const options = {{
      layout: {{ improvedLayout: true }},
      physics: {{
        stabilization: false,
        barnesHut: {{ springLength: 180, springConstant: 0.02 }}
      }},
      edges: {{ arrows: 'to', font: {{ align: 'middle' }} }},
      nodes: {{
        shape: 'dot',
        scaling: {{ min: 10, max: 30 }},
        font: {{ size: 12, face: 'Arial' }}
      }},
      interaction: {{ hover: true, tooltipDelay: 120 }},
    }};
    new vis.Network(container, data, options);
  </script>
</body>
</html>"""


def load_graph(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_payload(graph: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    for node in graph.get("nodes", []):
        label = node.get("url", "")
        title = f"Depth: {node.get('depth', 0)}<br>Trace: {' > '.join(node.get('trace', []))}"
        nodes.append(
            {
                "id": node["node_id"],
                "label": label,
                "title": title,
                "level": node.get("depth", 0),
            }
        )
    for edge in graph.get("edges", []):
        edges.append(
            {
                "from": edge["from"],
                "to": edge["to"],
                "label": edge.get("action", ""),
                "title": edge.get("action", ""),
            }
        )
    return {"nodes": nodes, "edges": edges}


def main():
    parser = argparse.ArgumentParser(description="Visualize replay graph JSON into an interactive HTML.")
    parser.add_argument("--graph", required=True, help="Path to outward_graph.json")
    parser.add_argument("--output", default="outputs/outward_graph.html", help="Output HTML file")
    args = parser.parse_args()

    graph = load_graph(Path(args.graph))
    payload = build_payload(graph)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.format(
        nodes_json=json.dumps(payload["nodes"]),
        edges_json=json.dumps(payload["edges"]),
    )
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved visualization to {out_path}")


if __name__ == "__main__":
    main()
