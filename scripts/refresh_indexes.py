from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def _collect_configs(configs_dir: Path) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for path in sorted(configs_dir.rglob("*")):
        if path.suffix not in {".yaml", ".yml"}:
            continue
        rel = path.relative_to(configs_dir).as_posix()
        group = rel.split("/", 1)[0] if "/" in rel else "."
        groups.setdefault(group, []).append(rel)
    return groups


def _collect_outputs(outputs_dir: Path) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    if not outputs_dir.exists():
        return entries
    for child in sorted(outputs_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith("."):
            continue
        run = {
            "run_id": child.name,
            "path": child.as_posix(),
            "has_graph": (child / "outward_graph.json").exists(),
            "has_node_library": (child / "node_library").exists(),
            "has_task_synthesis": any(
                p.is_dir() and p.name.startswith("task_") for p in child.iterdir()
            ),
            "mtime": child.stat().st_mtime,
        }
        entries.append(run)
    entries.sort(key=lambda x: x["mtime"], reverse=True)
    return entries


def _write_configs_index(configs_dir: Path, groups: dict[str, list[str]]) -> None:
    lines = ["# Config Index", ""]
    for group, files in sorted(groups.items()):
        lines.append(f"## {group}")
        lines.append("")
        for rel in files:
            lines.append(f"- `{rel}`")
        lines.append("")
    (configs_dir / "INDEX.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _write_outputs_index(outputs_dir: Path, entries: list[dict[str, object]]) -> None:
    lines = [
        "# Outputs Index",
        "",
        "| run_id | has_graph | has_node_library | has_task_synthesis | last_modified |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        ts = datetime.fromtimestamp(float(entry["mtime"])).strftime("%Y-%m-%d %H:%M:%S")
        lines.append(
            f"| `{entry['run_id']}` | {entry['has_graph']} | {entry['has_node_library']} | {entry['has_task_synthesis']} | {ts} |"
        )
    (outputs_dir / "INDEX.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    (outputs_dir / "index.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    configs_dir = root / "configs"
    outputs_dir = root / "outputs"
    config_groups = _collect_configs(configs_dir)
    outputs_entries = _collect_outputs(outputs_dir)
    _write_configs_index(configs_dir, config_groups)
    _write_outputs_index(outputs_dir, outputs_entries)


if __name__ == "__main__":
    main()
