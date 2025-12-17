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


收敛探索基类：新增 core/explore_base.py（或 pipeline/base.py）定义 Observation/Interaction/State dataclass、driver/策略的接口契约，封装 reset/restore/act/记录节点/统计，ReplayTreeExplorer 继承使用，减少探测逻辑散落在 explore 循环内部。
抽象配置：仿 syn/args.py，用 dataclass 封装 DriverConfig/PolicyConfig/ExploreConfig/AnnotateConfig，提供 pre_process（输出目录、日志、默认 prompt/模型），CLI 只做解析->构建 config-> explorer.run(config)。
策略升级（学 SynthAgent 分类+加权）：在 policy/category_llm.py 拆出 prompt 到 prompts/builders.py（如 CategorySelectionPromptBuilder），增加元素“新/旧/不可点击”权重，维护 url_visit_count、unclickable_pool 持久化到输出目录，rank 时叠加权重后采样。
统一 LLM 客户端：新增 llm/client.py（或 util）包装 OpenAI 调用、retry、token 统计，policy/annotate/agent 共享；CategoryLLM 仅构建消息，不直接持有 OpenAI 实例。
Prompt 管理重排：把 CategoryLLM/LLMRank 的 prompt 移到模板或 builder；现有 QA/ActionSemantic/TaskSynthesis/PageTasks 可以按 SynthAgent 风格增加字段（历史/URL/AXTree/目标环境描述）并用 JSON-only 响应格式。
Explore 循环拆分职责：ReplayTreeExplorer.explore 切成步骤：
collect_interactions(state)（可插 filters/AX 强制）
rank_and_sample(interactions, policy, pools, visit_counts)
execute(interaction)（driver.act + trace + edge label）
record(node/edge, artifacts, pools)
这样更易插入 SynthAgent 风格的“新元素优先、不可点击回避”逻辑。
存档与统计对齐：仿 SynthAgent 保存 db_status（状态计数/avg depth/avg actions）、gpt_usage.json，以及 nodes.jsonl/graph.jsonl 便于后续评分或训练数据生成。
Prompt 覆盖机制：利用 PromptManager 的 overrides（按站点）支持 JSON 配置覆盖，CategoryLLM prompt 也可被覆盖，方便不同站点调参。
执行/回放一致性：边 label 目前是 selector/ax_id；可像 SynthAgent 的 Action.get_action_str 定义标准 action schema（click/type/scroll/goto），用于回放和下游训练。
