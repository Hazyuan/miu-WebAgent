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
    :root {
      --bg: #0f172a;
      --panel: #111827;
      --accent: #22d3ee;
      --text: #e5e7eb;
      --muted: #9ca3af;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 0;
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      display: flex; flex-direction: column; height: 100vh;
      background: radial-gradient(circle at 20% 20%, #1f2937, #0f172a 40%), #0f172a;
      color: var(--text);
    }
    #toolbar {
      padding: 12px 16px;
      background: var(--panel);
      border-bottom: 1px solid #1f2937;
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
      box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    }
    #network { flex: 1; width: 100%; }
    input[type="text"], input[type="number"] {
      padding: 6px 8px; font-size: 12px; background: #0b1220; border: 1px solid #1f2937; color: var(--text); border-radius: 6px;
    }
    button {
      padding: 8px 12px; font-size: 12px; cursor: pointer; border: 1px solid #1f2937; border-radius: 6px;
      background: linear-gradient(135deg, #1e293b, #0f172a);
      color: var(--text);
      transition: all 0.15s ease;
    }
    button:hover { border-color: var(--accent); color: #fff; box-shadow: 0 6px 16px rgba(34, 211, 238, 0.2); }
    .form-inline { display: flex; gap: 6px; align-items: center; }
    label { color: var(--muted); font-size: 12px; }
    /* ensure network always has height */
    #network { height: calc(100vh - 120px); min-height: 400px; }
  </style>
</head>
<body>
  <div id="toolbar">
    <button id="fitBtn">Fit</button>
    <button id="togglePhysicsBtn">Toggle Physics</button>
    <button id="deleteNodesBtn">Delete Selected Nodes</button>
    <button id="deleteEdgesBtn">Delete Selected Edges</button>
    <button id="exportBtn">Export JSON</button>
    <label style="display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);">
      <input type="checkbox" id="edgeLabelToggle" checked />
      显示边标签
    </label>
    <div class="form-inline">
      <label>New Node Label:</label>
      <input id="newNodeLabel" type="text" placeholder="url or label" size="24" />
      <button id="addNodeBtn">Add Node</button>
    </div>
    <div class="form-inline">
      <label>New Edge from</label>
      <input id="edgeFrom" type="number" style="width:70px;" />
      <label>to</label>
      <input id="edgeTo" type="number" style="width:70px;" />
      <input id="edgeLabel" type="text" placeholder="action" size="12" />
      <button id="addEdgeBtn">Add Edge</button>
    </div>
  </div>
  <div id="network"></div>
  <script>
    (() => {
      const layoutMode = "__LAYOUT__";
      const resolvedLayout = layoutMode === "__LAYOUT__" ? "force" : layoutMode;
      const nodeData = __NODES__;
      const edgeData = __EDGES__;
      const nodesDS = new vis.DataSet(nodeData);
      const edgesDS = new vis.DataSet(edgeData);
      edgesDS.forEach(edge => {
        if (!edge.originalLabel) {
          edgesDS.update({ id: edge.id, originalLabel: edge.label || "" });
        }
      });
      const container = document.getElementById('network');
      const data = { nodes: nodesDS, edges: edgesDS };
      const options = {
        layout: { improvedLayout: true },
        physics: {
          stabilization: false,
          barnesHut: { springLength: 180, springConstant: 0.02 }
        },
        edges: { arrows: 'to', font: { align: 'middle', color: '#cbd5e1' }, color: { color: '#38bdf8' } },
        nodes: {
          shape: 'dot',
          size: 16,
          borderWidth: 1,
          color: { background: '#1e293b', border: '#22d3ee', highlight: { background: '#0ea5e9', border: '#22d3ee' } },
          font: { size: 12, face: 'Inter', color: '#e2e8f0' }
        },
        interaction: { hover: true, tooltipDelay: 120 },
      };
      if (resolvedLayout === "hierarchical") {
        options.layout = {
          hierarchical: {
            enabled: true,
            direction: "UD",
            sortMethod: "directed",
            levelSeparation: 120
          }
        };
        options.physics = { enabled: false };
      }
      const network = new vis.Network(container, data, options);

      const fitBtn = document.getElementById('fitBtn');
      const togglePhysicsBtn = document.getElementById('togglePhysicsBtn');
      const deleteNodesBtn = document.getElementById('deleteNodesBtn');
      const deleteEdgesBtn = document.getElementById('deleteEdgesBtn');
      const addNodeBtn = document.getElementById('addNodeBtn');
      const addEdgeBtn = document.getElementById('addEdgeBtn');
      const exportBtn = document.getElementById('exportBtn');
      const edgeLabelToggle = document.getElementById('edgeLabelToggle');

      let physicsEnabled = resolvedLayout !== "hierarchical";
      let showEdgeLabels = true;

      const applyEdgeLabels = () => {
        const updates = [];
        edgesDS.forEach(edge => {
          const lbl = edge.originalLabel || "";
          updates.push({ id: edge.id, label: showEdgeLabels ? lbl : "" });
        });
        if (updates.length) edgesDS.update(updates);
      };

      fitBtn.onclick = () => network.fit();
      togglePhysicsBtn.onclick = () => {
        physicsEnabled = !physicsEnabled;
        network.setOptions({ physics: physicsEnabled });
      };

      deleteNodesBtn.onclick = () => {
        const selection = network.getSelectedNodes();
        if (selection.length === 0) return;
        edgesDS.forEach(edge => {
          if (selection.includes(edge.from) || selection.includes(edge.to)) {
            edgesDS.remove(edge.id);
          }
        });
        nodesDS.remove(selection);
      };

      deleteEdgesBtn.onclick = () => {
        const selection = network.getSelectedEdges();
        if (selection.length === 0) return;
        edgesDS.remove(selection);
      };

      addNodeBtn.onclick = () => {
        const label = document.getElementById('newNodeLabel').value.trim();
        if (!label) return;
        const currentIds = nodesDS.getIds();
        const maxId = currentIds.length ? Math.max(...currentIds) : 0;
        const newId = maxId + 1;
        nodesDS.add({ id: newId, label, title: label, level: 0 });
        document.getElementById('newNodeLabel').value = '';
      };

      addEdgeBtn.onclick = () => {
        const from = parseInt(document.getElementById('edgeFrom').value, 10);
        const to = parseInt(document.getElementById('edgeTo').value, 10);
        const label = document.getElementById('edgeLabel').value.trim();
        if (Number.isNaN(from) || Number.isNaN(to)) return;
        const edgeId = `e_${from}_${to}_${Math.random().toString(36).slice(2, 7)}`;
        edgesDS.add({ id: edgeId, from, to, label, originalLabel: label, title: label });
        document.getElementById('edgeFrom').value = '';
        document.getElementById('edgeTo').value = '';
        document.getElementById('edgeLabel').value = '';
        applyEdgeLabels();
      };

      exportBtn.onclick = () => {
        const nodesData = nodesDS.get();
        const edgesData = edgesDS.get();
        const payload = {
          nodes: nodesData,
          edges: edgesData.map(e => ({ from: e.from, to: e.to, label: e.originalLabel || e.label, title: e.title })),
        };
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'graph_edited.json';
        a.click();
        URL.revokeObjectURL(url);
      };

      edgeLabelToggle.onchange = (e) => {
        showEdgeLabels = e.target.checked;
        applyEdgeLabels();
      };
      applyEdgeLabels();
    })();
  </script>
</body>
</html>"""


def load_graph(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_payload(graph: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    meta_by_id = {}
    has_fine = False
    for node in graph.get("nodes", []):
        meta = node.get("metadata", {}) or {}
        if meta.get("origin") == "fine_grained":
            has_fine = True
        meta_by_id[node["node_id"]] = meta
    for node in graph.get("nodes", []):
        label = node.get("url", "")
        trace = " > ".join(node.get("trace", []))
        title = f"Depth: {node.get('depth', 0)}<br>Trace: {trace}"
        meta = meta_by_id.get(node["node_id"], {})
        is_fine = meta.get("origin") == "fine_grained"
        iteration = int(meta.get("iteration", 1) or 1)
        title += f"<br>Stage: {'fine' if is_fine else 'base'} | Iteration: {iteration}"
        base_palette = ["#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8"]
        fine_palette = ["#34d399", "#10b981", "#059669", "#047857"]
        base_idx = (iteration - 1) % len(base_palette)
        fine_idx = (iteration - 1) % len(fine_palette)
        node_color = (
            {"background": fine_palette[fine_idx], "border": "#22c55e"}
            if is_fine
            else {"background": base_palette[base_idx], "border": "#38bdf8"}
        )
        node_entry = {
            "id": node["node_id"],
            "label": label,
            "title": title,
            "level": node.get("depth", 0),
            "color": node_color,
        }
        nodes.append(node_entry)
    for edge in graph.get("edges", []):
        child_meta = meta_by_id.get(edge["to"], {})
        action_type = child_meta.get("action_type") or edge.get("action_type") or "action"
        ax_id = child_meta.get("ax_id_parent") or child_meta.get("ax_id") or edge.get("ax_id") or ""
        target_url = child_meta.get("target_url") or edge.get("target_url") or ""
        action_desc = (
            child_meta.get("action_desc_parent")
            or child_meta.get("action_desc")
            or edge.get("action_text")
            or child_meta.get("action_template_parent")
            or child_meta.get("action_template")
            or edge.get("action")
            or ""
        )
        action_desc = str(action_desc).replace("\n", " ").strip()
        if len(action_desc) > 80:
            action_desc = action_desc[:77] + "..."
        base = f"{action_type}({ax_id})" if ax_id else f"{action_type}()"
        action_label = f"{base} where id is {action_desc}" if action_desc else base
        title = action_label
        if target_url:
            title += f"<br>{target_url}"
        edges.append(
            {
                "from": edge["from"],
                "to": edge["to"],
                "label": action_label,
                "originalLabel": action_label,
                "title": title,
            }
        )
    return {"nodes": nodes, "edges": edges}


def main():
    parser = argparse.ArgumentParser(description="Visualize replay graph JSON into an interactive HTML.")
    parser.add_argument("--graph", required=True, help="Path to outward_graph.json")
    parser.add_argument("--output", default="outputs/outward_graph.html", help="Output HTML file")
    parser.add_argument("--layout", choices=["force", "hierarchical"], default="force", help="Graph layout style.")
    args = parser.parse_args()

    graph = load_graph(Path(args.graph))
    payload = build_payload(graph)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = (
        HTML_TEMPLATE.replace("__NODES__", json.dumps(payload["nodes"]))
        .replace("__EDGES__", json.dumps(payload["edges"]))
        .replace("__LAYOUT__", args.layout)
    )
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved visualization to {out_path}")


if __name__ == "__main__":
    main()
