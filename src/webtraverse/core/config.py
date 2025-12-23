from __future__ import annotations

import shutil
import subprocess
import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

from ..drivers import BrowserGymRunner, HttpFetcher, PlaywrightDriver
from ..pipeline import AnnotationPipeline
from ..policy import AXTreeSelectionPolicy, CategoryLLMPolicy, HeuristicPolicy, LLMActionPolicy
from ..prompts import PromptManager
from ..env import load_env

logger = logging.getLogger(__name__)

load_env()
_state_generated: set[str] = set()


def _default_paths(base_url: str) -> Tuple[Path, Path]:
    """
    Build a timestamped output dir per site to avoid overwriting runs.
    """
    from datetime import datetime

    parsed = urlparse(base_url)
    host = parsed.netloc or parsed.path.split("/")[0]
    slug = host.replace(":", "_").replace("/", "_") or "site"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path("outputs") / f"{slug}_{stamp}"
    return base_dir / "outward_graph.json", base_dir / "node_library"


def _infer_site(base_url: Optional[str]) -> Optional[str]:
    """
    Best-effort site name inference from base_url (port/path/env).
    """
    base_url = base_url or ""
    parsed = urlparse(base_url)
    port = parsed.port
    path = parsed.path
    if isinstance(path, bytes):  # defensive: avoid TypeError on startswith
        path = path.decode("utf-8", errors="ignore")
    netloc = parsed.netloc

    port_map = {
        7770: "shopping",
        7780: "shopping_admin",
        9999: "reddit",
        8023: "gitlab",
        3000: "map",
        8888: "wikipedia",
    }
    if port in port_map:
        return port_map[port]
    if path.startswith("/admin"):
        return "shopping_admin"

    env_map = {
        "SHOPPING": "shopping",
        "SHOPPING_ADMIN": "shopping_admin",
        "REDDIT": "reddit",
        "GITLAB": "gitlab",
        "MAP": "map",
        "WIKIPEDIA": "wikipedia",
    }
    for env_key, name in env_map.items():
        val = os.environ.get(env_key, "")
        if val and base_url.startswith(val):
            return name
    # fallback by host match
    for env_key, name in env_map.items():
        val = os.environ.get(env_key, "")
        if val and urlparse(val).netloc == netloc:
            return name
    return None


def _ensure_storage_state(base_url: str, storage_state: Optional[str], auth_folder: Path) -> Optional[str]:
    """
    If storage_state is provided and exists, return it.
    Otherwise always regenerate via auto_login script for inferred site.
    """
    if storage_state:
        if Path(storage_state).exists():
            return storage_state
        else:
            logger.warning("storage_state %s not found; will try auto-login.", storage_state)

    site = _infer_site(base_url)
    if site is None:
        logger.warning("Could not infer site from base_url=%s; proceed without storage_state.", base_url)
        return storage_state

    target_state = auth_folder / f"{site}_state.json"
    # If we've already generated for this site in this process and the file exists, reuse.
    if site in _state_generated and target_state.exists():
        return str(target_state)

    default_script = Path(__file__).resolve().parent.parent / "scripts" / "auto_login.py"
    script_path = Path(os.environ.get("AUTO_LOGIN_SCRIPT", default_script))
    if not script_path.exists():
        logger.warning("Auto-login script %s not found; proceed without storage_state.", script_path)
        return storage_state

    cmd = [
        "python",
        "-m",
        "webtraverse.scripts.auto_login",
        "--site_list",
        site,
        "--auth_folder",
        str(auth_folder),
    ]
    logger.info("Auto-login: generating storage_state for site=%s via %s", site, script_path)
    auth_folder.mkdir(parents=True, exist_ok=True)
    try:
        if target_state.exists():
            try:
                target_state.unlink()
            except Exception:
                pass
        env = os.environ.copy()
        env.setdefault("HOMEPAGE", base_url)
        site_env_map = {
            "shopping": "SHOPPING",
            "shopping_admin": "SHOPPING_ADMIN",
            "reddit": "REDDIT",
            "gitlab": "GITLAB",
            "map": "MAP",
            "wikipedia": "WIKIPEDIA",
        }
        if site in site_env_map:
            env[site_env_map[site]] = base_url
        subprocess.run(cmd, check=True, env=env)
    except Exception as exc:
        logger.warning("Auto-login failed: %s", exc)
        return storage_state

    if target_state.exists():
        logger.info("Auto-login produced %s", target_state)
        _state_generated.add(site)
        return str(target_state)
    logger.warning("Auto-login did not produce expected %s; proceed without storage_state.", target_state)
    return storage_state


@dataclass
class DriverConfig:
    mode: str = "http"  # http | browsergym | playwright | scriptenv
    storage_state: Optional[str] = None
    timeout_ms: int = 30000
    include_url_in_axtree: bool = False

    def build(self, base_url: str, auth_dir: Path):
        resolved_state = _ensure_storage_state(base_url, self.storage_state, auth_dir)
        if self.mode == "browsergym":
            return BrowserGymRunner(
                headless=True,
                storage_state_path=resolved_state,
                env_kwargs={},
                nav_timeout_ms=self.timeout_ms,
            )
        if self.mode == "http":
            return HttpFetcher(storage_state=resolved_state)
        if self.mode == "playwright":
            return PlaywrightDriver(headless=True, storage_state=resolved_state, timeout_ms=self.timeout_ms)
        if self.mode == "scriptenv":
            from ..drivers.scriptenv import ScriptEnvDriver

            return ScriptEnvDriver(
                headless=True,
                storage_state=resolved_state,
                timeout_ms=self.timeout_ms,
                include_url_in_axtree=self.include_url_in_axtree,
            )
        raise ValueError(f"Unknown driver mode {self.mode}")

    @classmethod
    def from_args(cls, args) -> "DriverConfig":
        return cls(mode=args.driver, storage_state=args.storage_state, timeout_ms=args.timeout_ms)


@dataclass
class PolicyConfig:
    name: str = "heuristic"  # heuristic | category-llm | axtree_selection | llm_action
    model: str = "gpt-4o-mini"
    per_page: int = 6
    max_per_category: int = 2

    def build(self, prompt_manager: Optional[PromptManager] = None):
        builder = None
        if prompt_manager:
            try:
                builder = prompt_manager.get_builder("category_selection")
            except Exception:
                builder = None
        if self.name == "category-llm":
            return CategoryLLMPolicy(
                model=self.model,
                per_page=self.per_page,
                max_per_category=self.max_per_category,
                prompt_builder=builder,
            )
        if self.name in {"axtree_selection", "axtree-llm"}:
            axtree_builder = None
            if prompt_manager:
                try:
                    axtree_builder = prompt_manager.get_builder("axtree_selection")
                except Exception:
                    axtree_builder = None
            return AXTreeSelectionPolicy(
                model=self.model,
                per_page=self.per_page,
                max_per_category=self.max_per_category,
                prompt_builder=axtree_builder,
            )
        if self.name == "llm_action":
            action_builder = None
            if prompt_manager:
                try:
                    action_builder = prompt_manager.get_builder("action_selection")
                except Exception:
                    action_builder = None
            return LLMActionPolicy(
                model=self.model,
                per_page=self.per_page,
                prompt_builder=action_builder,
            )
        return HeuristicPolicy(per_page=self.per_page)

    @classmethod
    def from_args(cls, args) -> "PolicyConfig":
        return cls(
            name=args.policy,
            model=args.llm_model,
            per_page=args.per_page,
            max_per_category=args.max_per_category,
        )


@dataclass
class AnnotateConfig:
    enabled: bool = False
    prompts_dir: str = "src/webtraverse/prompts/templates"
    prompt_overrides: Optional[str] = None
    prompt_site: Optional[str] = None
    model: Optional[str] = None
    fallback_model: Optional[str] = None

    def build(self):
        if not self.enabled:
            return None
        pm = PromptManager.from_root(
            root=Path(self.prompts_dir).parent.parent,  # expects root/prompts/templates
            overrides_path=Path(self.prompt_overrides) if self.prompt_overrides else None,
            site=self.prompt_site,
        )
        client = None
        try:
            from openai import OpenAI

            client = OpenAI()
            client.model = self.model or self.fallback_model or "gpt-4o-mini"
        except Exception:
            client = None
        return AnnotationPipeline(pm, llm_client=client)

    @classmethod
    def from_args(cls, args) -> "AnnotateConfig":
        return cls(
            enabled=bool(args.annotate),
            prompts_dir=args.prompts_dir,
            prompt_overrides=args.prompt_overrides,
            prompt_site=args.prompt_site,
            model=args.annotator_model,
            fallback_model=args.llm_model,
        )


@dataclass
class ExploreConfig:
    base_url: str
    max_depth: int = 4
    max_nodes: int = 96
    per_page: int = 8
    dedup_mode: str = "dom"
    concurrency: int = 1
    output: Optional[str] = None
    node_dir: Optional[str] = None
    clean_output: bool = False

    def resolve_paths(self) -> tuple[Path, Path]:
        auto_output, auto_node_dir = _default_paths(self.base_url)
        output_path = Path(self.output) if self.output else auto_output
        node_dir = Path(self.node_dir) if self.node_dir else auto_node_dir
        if self.clean_output and not self.output and not self.node_dir:
            shutil.rmtree(output_path.parent, ignore_errors=True)
        return output_path, node_dir

    @classmethod
    def from_args(cls, args) -> "ExploreConfig":
        return cls(
            base_url=args.base_url,
            max_depth=args.max_depth,
            max_nodes=args.max_nodes,
            per_page=args.per_page,
            dedup_mode=args.dedup_mode,
            concurrency=args.concurrency,
            output=args.output,
            node_dir=args.node_dir,
            clean_output=bool(args.clean_output),
        )
