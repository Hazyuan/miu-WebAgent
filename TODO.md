# WebTraverse 优化待办

- [x] 探索基类与统一数据模型：抽象 `State/Action/Interaction` 与节点/边记录，避免在 `ReplayTreeExplorer.explore` 中散落 dict。
- [x] 配置集中化：用 dataclass 包装 Driver/Policy/Explore/Annotate 配置，提供 `pre_process`（输出路径、日志、默认模型/提示词）。
- [x] 策略升级（参考 SynthAgent）：元素按类别 LLM 分类 + 新旧/不可点击池/访问计数加权采样，持久化 pools 与 visit counts。
- [x] LLM 调用统一化：新增共享客户端（重试 + token 统计），Policy/Annotator/Agent 共用。
- [x] Prompt 管理：将 CategoryLLM/LLMRank 提示迁移到 `prompts/builders.py`/模板，支持站点覆盖。
- [x] 探索循环拆分：抽 `collect_interactions`、`rank_and_sample`、`execute`、`record` 可插钩子，便于策略/过滤/奖励扩展。
- [x] 统计与落盘对齐：保存 `db_status`、`gpt_usage`、`nodes.jsonl/graph.jsonl`，方便后续评分/训练。
- [x] Prompt 覆盖：完善 `PromptManager` 站点级 override，用 JSON 配置覆盖默认模板。
- [x] 标准 action schema：定义 click/type/scroll/goto 的统一格式用于回放/训练，避免 selector/bid 混用。
- [x] Driver 观测/动作统一：提供 `Observation.build` 规范输出（url/html/ax_nodes/ax_tree_text/extra_props/storage_state），各 driver 使用同一入口。

## Driver/观测修复（参考 SynthAgent ScriptBrowserEnv 与 ServiceNow BrowserGym）
- [x] 补全 ScriptEnvDriver（SynthAgent 同款）：将 `src/webtraverse/drivers/scriptenv.py` 挪入本仓驱动并挂到 `DriverConfig(mode="scriptenv")`，直接调用 `browser_env.envs.ScriptBrowserEnv`（`observation_type="accessibility_tree"`、`current_viewport_only=True`）。用 `info["observation_metadata"]["text"]["obs_nodes_info"]` 解析出 `ax_nodes`（id/role/name/backend_id/union_bound）和 `obs["text"]` 作为 `ax_tree_text`，带上 `storage_state/page_url`，动作使用 `create_goto_url_action/create_id_based_action`，避免回退到裸 Page.click/fill。
- [x] PlaywrightDriver 观测提升：使用 CDP (`Accessibility.getFullAXTree` + bounding rect) 生成 SynthAgent 风格的树字符串（含 Tab 标题）和 bounds，而不是 `page.accessibility.snapshot(interesting_only=True)`；在失败时兜底但仍返回上次 url/html；提取 backendNodeId->bounding rect 写入 `ax_nodes`，便于后续 match/回放。
- [x] BrowserGymRunner obs 对齐：不要再调 `page.accessibility.snapshot`，而是将 env 返回的 `axtree_object`（节点含 `browsergym_id`）和 `extra_element_properties` 合并成 `ax_nodes`/`ax_tree_text`（role/name/bid/bbox/clickable/visibility），保留原始对象到 `axtree_object/extra_props`，并落盘 url/html/open_pages_urls。
- [x] BrowserGymRunner action 适配：默认 action_adapter 只产出 HighLevelActionSet 字符串 `click('bid')`/`fill('bid', "text")`/`goto(url)`，无 bid 时走 `report_infeasible` 或跳过，移除 dict fallbacks（现有 `HighLevelActionSet().to_python_code` 无法解析 dict）。restore/reset 时通过 `pw_context_kwargs.storage_state` 透传 cookie。
- [ ] WebArena props -> Interaction：利用 BrowserGym 的 `axtree_object`/`extra_element_properties` 补充 `role/tag/text/href` 字段再喂给 `extract_webarena_actions`，或直接在 driver 中构造 Interaction 列表（click/type 带 bid 和 target_url），确保 `require_ax_id=True` 场景可用。

## 细粒度探索（LLM Action Selection）
目标：第一阶段用非 LLM 的策略构图；细粒度阶段从第一阶段图中的节点作为起点，重置环境并 prompt LLM 选择下一步动作，继续扩展图（结果单独落盘）。

- [x] 新增分阶段运行配置（YAML + 覆写）：
  - `webtraverse-search --config run.yaml` 读取分阶段配置；支持 `--set key=value` 覆写（优先级高于 YAML）。
  - YAML 结构建议：
    ```yaml
    run:
      output_root: outputs
      stages:
        - name: base
          explore:
            max_depth: 4
            max_nodes: 96
            per_page: 8
          policy:
            name: heuristic
        - name: fine_grained
          seed_graph: outputs/.../outward_graph.base.json
          seed_selector: frontier_diverse
          explore:
            max_nodes: 64
            per_node: 4
          policy:
            name: llm_action
    ```
  - 输出路径约定（分阶段子目录）：`outputs/<run_id>/<stage_name>/outward_graph.json`、`nodes.jsonl`、`edges.jsonl`、`node_library/`、`stats.json`、`selection.json`、`prompts.jsonl`，不合并。

- [x] 新增分阶段执行器与 Agent：
  - 新建 `pipeline/staged_runner.py`（或 `pipeline/staged_explorer.py`）统一调度多阶段。
  - 在 `src/webtraverse/agents/` 新增 `action_selector_agent.py`（LLM 动作选择），由 pipeline 组合使用。
  - 起点恢复：使用节点的 `url + storage_state` 直接 `driver.restore(...)`，无需重放 trace。
  - 细粒度阶段去重：以 `ax_tree_text`/AXTree hash 为主，URL 不参与去重；缺失 AXTree 时回退 DOM hash，保证细粒度探索。

- [x] 节点选择策略（细粒度起点）：
  - 默认策略：`frontier + diversity + visit-penalty`。
    - frontier：深度=第一阶段 max_depth 的节点。
    - diversity：按 URL 前缀/路径前两级分桶（或按站点自定义规则），每桶采样 1~k 个。
    - visit-penalty：使用 `visit_counts[url]` 对节点打折（例如 `score *= 1 / (1 + log(1+visits))`），降低重复访问节点权重。
  - 可配置策略：`leaf`（出度为 0）、`random_k`、`lowest_out_degree`、`highest_uncertainty`（基于分类 entropy 或无 LLM 类别）、`recently_added`。
  - 输出 `<stage_name>_selection.json` 记录选择依据与候选集，便于复现实验。

- [x] 细粒度动作选择策略（LLM Action Agent）：
  - 在 `agents/action_selector_agent.py` 实现“从候选交互中挑下一步”，由 PromptManager 提供模板。
  - Prompt 格式（严格 JSON）：输入 `page_url`、`node_trace`、候选交互列表（action_type/desc/selector/target_url/ax_id）、`selection_context`（已探索/不可点/访问计数）；输出 `{"indexes":[...], "rationale":""}`，支持 top-k + `skip`。
  - 解析失败或 LLM 不可用时回退到 `HeuristicPolicy`。

- [ ] 细粒度交互抽取与上下文增强：
  - 复用 `ReplayTreeExplorer._collect_interactions`；必要时提高候选上限（`per_page * 4`）。
  - 若存在 `node_library/node_<id>/meta.json`，将 `ax_tree_text`/`page_html` 作为 prompt 附加上下文（可控开关）。
  - 记录每次 prompt 的候选快照和 LLM 响应到 `<stage_name>_prompts.jsonl`，便于分析。

- [x] 图构建与落盘：
  - 细粒度阶段单独构图，不合并第一阶段图；用 `source_node_id/source_graph_path` 标记起点来源。
  - 若新节点被去重，则只加边不加节点；统计 `stage_new_nodes/edges`。
  - 节点标识采用 `url_node_id`（URL 级）+ `state_id`（AXTree 级）；同一 URL 下维护子状态列表（AXTree hash -> node_id）。
  - 状态图方案（推荐）：以 `axtree_hash` 为主键，URL 仅作为属性；动作导致 AXTree/DOM 变化即新节点，并过滤“无变化动作”以控制膨胀。
  - `nodes.jsonl`/`edges.jsonl` 中增加 `stage` 字段（阶段名），便于区分来源。

- [ ] 与 `PageExplorerAgent` 的关系说明（注释/README）：
  - `PageExplorerAgent` 仅负责“页面任务/QA”标注，不负责动作选择。
  - 细粒度动作选择由 `action_selector_agent.py` 完成，二者职责分离但可共享 LLM client。

- [ ] 复用 Go-Browse/SynthAgent 的思路（落地细化）：
  - Go-Browse：在动作选择 prompt 中引入 “action set + recent history”，并明确可用动作语法，降低 LLM 输出歧义。
  - SynthAgent：先做候选交互的轻量分类（或复用 category-llm），按类别限额采样，并维护不可点击池、访问计数、已探索集合做权重惩罚。
  - 将这些状态持久化到 `<stage_name>_selection.json`，保证复现。

- [ ] 测试与验证：
  - 单测：节点选择策略、LLM 输出解析、AXTree-only 去重逻辑。
  - E2E：固定输出目录下跑第一阶段 + 细粒度阶段，确认图规模增长且无重复死循环。

## 图精炼（Refine Graph / 重要性与方向标注）
- [ ] 第一阶段结束后执行 refine：为每个节点标注“重要性/可探索方向/推荐任务类型”，用于种子选择与分析。
  - 重要性维度：信息价值、可交互性、覆盖新模块潜力、用户价值（可用 1-5 分）。
  - 方向标注：推荐探索的功能区/任务类型（如 搜索/筛选/详情/设置/管理/提交/导航）。
  - 输出写回：`nodes.jsonl` 中新增 `importance_score`、`explore_tags`、`task_hints`。
- [ ] 与 AnnotationPipeline 集成：
  - 新增 prompt builder（如 `graph_refine`），输入 URL + AXTree + 现有 page_tasks + QA 摘要。
  - AnnotationPipeline 增加可选 `refine_nodes=True` 分支，调用 LLM 输出 JSON：
    `{"importance_score": int, "explore_tags": [...], "task_hints": [...]}`。
  - 允许在 staged runner 中配置：`annotate.refine=true`，或提供独立脚本离线跑 refine。
