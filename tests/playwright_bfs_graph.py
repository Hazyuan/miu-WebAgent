from __future__ import annotations

import argparse
import hashlib
import logging
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urldefrag, urlparse

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from playwright.sync_api import sync_playwright

from webtraverse.core.config import _ensure_storage_state
from webtraverse.core.dedup import canonicalize_url
from webtraverse.core.graph import ReplayGraph
from webtraverse.env import load_env
from webtraverse.pipeline.output import write_graph_html


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(levelname)s] %(name)s: %(message)s",
    )


def _hash_html(html: str) -> str:
    return hashlib.sha256((html or "").encode("utf-8", errors="ignore")).hexdigest()


def _is_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"}


def _is_blocked_url(url: str) -> bool:
    lowered = url.lower()
    return any(token in lowered for token in ("/logout", "logout", "signout", "sign_out"))


def _collect_links(page, base_url: str) -> List[Tuple[str, str]]:
    raw_links = page.evaluate(
        """
        () => Array.from(document.querySelectorAll('a[href]')).map(a => ({
          href: a.getAttribute('href') || '',
          text: (a.innerText || a.textContent || '').trim(),
          aria: (a.getAttribute('aria-label') || '').trim()
        }))
        """
    )
    links: List[Tuple[str, str]] = []
    for entry in raw_links or []:
        href = (entry.get("href") or "").strip()
        if not href:
            continue
        abs_url, _ = urldefrag(urljoin(base_url, href))
        if not _is_http_url(abs_url):
            continue
        text = entry.get("text") or entry.get("aria") or ""
        links.append((abs_url, text.strip()))
    return links


def _expand_menus(page, max_clicks: int = 12) -> int:
    selectors = [
        "button[aria-expanded='false']",
        "[role='button'][aria-expanded='false']",
        "[aria-haspopup='true'][aria-expanded='false']",
        "button[data-toggle='collapse']",
        "button[data-action*='toggle']",
        ".menu-toggle",
        ".nav-toggle",
        ".sidebar-toggle",
    ]
    handles = []
    for sel in selectors:
        try:
            handles.extend(page.query_selector_all(sel))
        except Exception:
            continue
    clicked = 0
    for handle in handles:
        if clicked >= max_clicks:
            break
        try:
            if handle.get_attribute("aria-disabled") == "true":
                continue
            href = (handle.get_attribute("href") or "").strip()
            if href and href not in {"#", ""} and not href.lower().startswith("javascript:"):
                continue
            handle.click(timeout=2000)
            clicked += 1
        except Exception:
            continue
    if clicked:
        page.wait_for_timeout(200)
    return clicked


def _prefer_action_text(existing: str, candidate: str, target_url: str) -> str:
    if not existing:
        return candidate
    if existing.strip() == target_url and candidate and candidate.strip() != target_url:
        return candidate
    return existing


def _add_edge(
    graph: ReplayGraph,
    edge_index: Dict[Tuple[int, int], int],
    src_id: int,
    dst_id: int,
    action_text: str,
    target_url: str,
) -> None:
    pair = (src_id, dst_id)
    label = action_text or target_url
    if pair in edge_index:
        edge = graph.edges[edge_index[pair]]
        edge["action_text"] = _prefer_action_text(edge.get("action_text", ""), label, target_url)
        return
    edge_index[pair] = len(graph.edges)
    graph.edges.append(
        {
            "from": src_id,
            "to": dst_id,
            "action_type": "link",
            "action_text": label,
            "target_url": target_url,
        }
    )


def _pick_primary_parent(pending: List[Tuple[int, str, str]]) -> Tuple[Optional[int], Optional[str]]:
    if not pending:
        return None, None
    parent_id, action_text, _ = pending[0]
    return parent_id, action_text or None


def _record_pending(
    pending_links: Dict[str, List[Tuple[int, str, str]]],
    target_key: str,
    parent_tuple: Tuple[int, str, str],
    edge_mode: str,
) -> None:
    if edge_mode == "tree":
        if target_key not in pending_links:
            pending_links[target_key] = [parent_tuple]
        return
    pending_links.setdefault(target_key, []).append(parent_tuple)


def _resolve_storage_state(base_url: str, storage_state: Optional[str], auth_dir: Path) -> Optional[str]:
    return _ensure_storage_state(base_url, storage_state, auth_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BFS crawl from a base URL using Playwright and build a link graph.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--max-nodes", type=int, default=80)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--per-page", type=int, default=50, help="Max new links to enqueue per page.")
    parser.add_argument("--allow-external", action="store_true", help="Allow links to other domains.")
    parser.add_argument("--allow-logout", action="store_true", help="Include logout/signout links.")
    parser.add_argument("--expand-menus", action="store_true", help="Click common menu toggles before extracting links.")
    parser.add_argument("--max-menu-clicks", type=int, default=12)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--storage-state", default=None)
    parser.add_argument("--auth-dir", default="auth")
    parser.add_argument("--headful", action="store_true", help="Run browser with UI.")
    parser.add_argument("--output-dir", default="outputs/playwright_bfs_graph")
    parser.add_argument(
        "--edge-mode",
        choices=["tree", "full"],
        default="tree",
        help="tree: only keep discovery edges; full: keep all link edges.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    _setup_logging(args.log_level)

    base_url = args.base_url
    base_host = urlparse(base_url).netloc
    auth_dir = Path(args.auth_dir)
    storage_state = _resolve_storage_state(base_url, args.storage_state, auth_dir)
    if storage_state:
        logging.getLogger(__name__).info("Using storage_state=%s", storage_state)
    else:
        logging.getLogger(__name__).warning("No storage_state found; proceeding without login state.")

    graph = ReplayGraph(root_url=base_url)
    url_to_node: Dict[str, int] = {}
    edge_index: Dict[Tuple[int, int], int] = {}
    pending_links: Dict[str, List[Tuple[int, str, str]]] = {}
    queued: set[str] = set()
    visited: set[str] = set()

    start_key = canonicalize_url(base_url)
    queue: Deque[Tuple[str, int, str]] = deque([(base_url, 0, start_key)])
    queued.add(start_key)
    pending_links[start_key] = []

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=not args.headful,
            chromium_sandbox=False,
            args=["--disable-setuid-sandbox", "--disable-seccomp-filter-sandbox", "--disable-gpu-sandbox"],
        )
        ctx_kwargs = {"storage_state": storage_state} if storage_state else {}
        context = browser.new_context(**ctx_kwargs)
        page = context.new_page()
        page.set_default_timeout(args.timeout_ms)

        try:
            while queue and len(url_to_node) < args.max_nodes:
                url, depth, key = queue.popleft()
                queued.discard(key)
                if key in visited:
                    continue

                pending = pending_links.pop(key, [])
                try:
                    page.goto(url, wait_until="load", timeout=args.timeout_ms * 2)
                except Exception as exc:
                    logging.getLogger(__name__).warning("Failed to load %s: %s", url, exc)
                    continue

                final_url = page.url
                final_key = canonicalize_url(final_url)
                if final_key != key:
                    pending_links.setdefault(final_key, []).extend(pending)
                    pending = pending_links.pop(final_key, pending)
                if final_key in visited:
                    if final_key in url_to_node:
                        if args.edge_mode == "full":
                            for src_id, action_text, target_url in pending:
                                _add_edge(graph, edge_index, src_id, url_to_node[final_key], action_text, target_url)
                    continue

                if args.expand_menus:
                    _expand_menus(page, max_clicks=args.max_menu_clicks)

                html = page.content()
                dom_hash = _hash_html(html)

                parent_id, parent_action = _pick_primary_parent(pending)
                trace: List[str] = []
                if parent_id is not None:
                    trace = list(graph.nodes[parent_id].trace)
                    if parent_action:
                        trace.append(parent_action)

                edges_before = len(graph.edges)
                node_id = graph.add_node(
                    url=final_url,
                    dom_hash=dom_hash,
                    depth=depth,
                    parent_id=parent_id,
                    action_from_parent=parent_action,
                    storage_state=storage_state,
                    trace=trace,
                    metadata={"requested_url": url},
                )
                if parent_id is not None and len(graph.edges) > edges_before:
                    edge_index[(parent_id, node_id)] = len(graph.edges) - 1
                url_to_node[final_key] = node_id
                visited.add(final_key)

                if args.edge_mode == "full":
                    for src_id, action_text, target_url in pending:
                        if src_id == parent_id and action_text == parent_action:
                            continue
                        _add_edge(graph, edge_index, src_id, node_id, action_text, target_url)

                links = _collect_links(page, final_url)
                added = 0
                for target_url, link_text in links:
                    if not args.allow_external and urlparse(target_url).netloc != base_host:
                        continue
                    if not args.allow_logout and _is_blocked_url(target_url):
                        continue
                    target_key = canonicalize_url(target_url)
                    if target_key == final_key:
                        continue
                    action_text = link_text or target_url
                    if target_key in url_to_node:
                        if args.edge_mode == "full":
                            _add_edge(graph, edge_index, node_id, url_to_node[target_key], action_text, target_url)
                        continue
                    if depth + 1 > args.max_depth:
                        continue
                    if len(url_to_node) + len(queued) >= args.max_nodes:
                        continue
                    _record_pending(pending_links, target_key, (node_id, action_text, target_url), args.edge_mode)
                    if target_key not in queued and target_key not in visited:
                        queue.append((target_url, depth + 1, target_key))
                        queued.add(target_key)
                        added += 1
                        if args.per_page and added >= args.per_page:
                            break

                graph.nodes[node_id].metadata["links_found"] = len(links)
        finally:
            context.close()
            browser.close()

    graph_path = output_dir / "outward_graph.json"
    graph.save(graph_path)
    write_graph_html(graph_path, output_dir / "graph.html")

    logging.getLogger(__name__).info(
        "BFS done: nodes=%d edges=%d output=%s",
        len(graph.nodes),
        len(graph.edges),
        graph_path,
    )


if __name__ == "__main__":
    main()
