# TODO

## 核心架构与改进计划
- Stage lifecycle & runners  
  - [x] StageRunner 封装 base/fine 单阶段（run_staged 已使用）  
  - [x] IterativeRunner 统一 base+fine 循环，每轮同步合并图到 run_root/outward_graph.json  
  - [x] 入口与模式统一：CLI/pyproject 改为默认走 IterativeRunner，run_staged 也包装为迭代=1；run_iterative 支持单阶段（base-only）与 base+fine  
  - [x] Staged 兼容与收口：StageRunner 已改为迭代=1 的兼容层；旧入口标注弃用/移入 legacy（文档待补）
  - [ ] 产物结构文档：解释 iter_X/base+fine 子目录 + 根部合并图的用途，避免误解为重复输出
- 输出与持久化  
  - [x] 统一输出模块 pipeline/output.py，用于 nodes/edges/stats/graph.html  
  - [ ] 覆盖所有入口的测试与回归（特别是 run_iterative 脚本入口）
- 指纹/去重策略  
  - [x] 统一指纹注册 resolve_fingerprint，Base/Fine 支持注入  
  - [ ] 扩展 URL 组合策略/更多模式，确保所有入口使用该注册器并测试
- Driver 生命周期/并行  
  - [x] DriverManager 支持 pool_size/warmup_pool，health 计数（created/failed/closed/active）  
  - [ ] 失败重建与健康日志输出；池监控指标
- 无用/占位逻辑  
  - [x] _update_node_valid_actions 记录 valid_actions_count（最佳努力）
- 新阶段设计  
  - [ ] 任务合成/轨迹生成阶段规范  
  - [ ] 验证/回放阶段规范（成功率+动作序列落盘）  
  - [ ] 数据集导出阶段规范（schema/过滤/拆分）
- 测试/文档  
  - [ ] Snapshot 测试 stats/nodes/edges，去重确定性测试  
  - [ ] README/示例：多站点、迭代模式、成本日志、并发配置、脚本入口说明

## 工程 & 运行问题
- [x] run_iterative 脚本入口对齐新 IterativeRunner，CLI/webtraverse-search 默认使用迭代逻辑（pyproject 脚本入口已更新）。  
- [ ] 模式收敛：默认只支持迭代模式（迭代=1 等同原 staged），旧 staged 代码/入口移动到 legacy 并标注弃用（代码已迁，文档/README 待更新）。  
- [ ] Parallelization strategy：完善 DriverManager 失败重建 & 健康日志；可选 NodeArtifactWriter 异步写。  
- [ ] Config 示例更新：shopping_scriptenv_iter.yaml/multi_site_iter.yaml + README，说明 base_urls、多阶段、并发。  
- [ ] 环境/依赖：scriptenv 依赖缺失（beartype/gymnasium/numpy/Pillow、openai 等）时策略与交互受限，需明确安装指引或默认降级（policy=heuristic/driver=http）。  
- [ ] Ctrl+C 行为：默认已关闭信号守护；如需启用，需配置 run.graceful_shutdown=true 并文档化。

## 运行行为发现
- [ ] 迭代输出结构：每轮在 run_root/iter_X/base+fine_grained 下落盘，并在 run_root/outward_graph.json 持续写入最新合并图（已实现 mkdir+每轮同步）；需文档提示。  
- [ ] fine_grained 节点过少：scriptenv AXTree/依赖缺失时交互为空，require_ax_id+axtree 去重过严；可改用 http/playwright + require_ax_id=false + dedup_mode=dom/both，或补齐依赖并调大 per_node/seed_limit。

## 待执行动作
- [x] 修复 run_iterative 脚本入口（webtraverse/scripts/run_iterative.py 或 CLI）指向新 IterativeRunner。  
- [x] 移动 legacy：synthesize_tasks.py + run_base/fine/outward 已移至 src/webtraverse/legacy/scripts；pyproject 脚本入口已换新。  
- [ ] run_staged 文档标注 legacy，README/示例添加迭代模式使用方法与产物说明。  
- [ ] 视需求调整 fine 阶段配置（降级 driver/policy 或补依赖）以获得更多节点。

## 探索策略优化（shopadmin_scriptenv_iter_20251222_044551）
- [ ] 现状诊断：统计重复 URL/动作（当前 10 nodes、3 unique URLs，dashboard 重复 6 次）、查看 prompts.jsonl 与 llm_debug.jsonl 里的候选与模型选择，抽样对比 target_url 缺失的情况；确认 AX-only 提取导致模型只看见无 target_url 的菜单。  
- [ ] ScriptEnv AX-only 流水线：保持 AXTree 作为唯一交互源，不做 DOM 回落，避免 ax_id 与 DOM selector 不一致。  
- [ ] AXTree-first policy（新增模式）：在 base 阶段提供 AXTree text + visit_counts/explored/unclickable，让模型直接返回 ax_id/role 的分类与推荐动作（click/type）。输出 {category, ax_ids[]} 或 indexes 对应 AX 节点顺序，driver 直接用 ax_id 执行。  
- [ ] Base policy 提升：在 CategorySelectionPromptBuilder 文案中显式要求“优先未访问、有 target_url（若存在）、少重复动作”；在 _apply_order_with_weights 中加入硬规则：无 target_url 但 ax_id 可执行的动作允许尝试，但对重复 (url, action) 频次超阈直接跳过；必要时回退至少选出 k 个可导航或可触发状态变化的 ax_id。  
- [ ] 全局动作去重：利用 selection_state（visit_counts/unclickable/explored）增加跨迭代的动作计数，维护 (canonical_url, ax_id/action) 频次，超过阈值在 policy 排序前剔除或极大降权，避免同页菜单被无限重试。  
- [ ] 种子/前沿选择：调整 base 阶段 seed_selector 与逻辑，优先使用上一轮 fine_grained 产出的新节点（携带 storage_state）作为 frontier，避免每轮只从旧节点展开；新增 selector 选最近 iteration 或 origin=fine_grained 的叶子。  
- [ ] Fine-grained 提升：更新 ActionSelectionPromptBuilder 提示语，强调展开下拉/折叠/过滤器、对输入框填入上下文相关内容；在 LLMActionPolicy 回退中，确保至少选取若干 type+click 组合（含 text_hint）以触发状态变化。  
- [ ] Base-Fine 循环衔接：确认 fine 阶段新增节点的 storage_state 可被 base 阶段复用；在每轮结束前记录 fine 阶段发现的 in-page 链接/AXState，下一轮 base seeds 覆盖这些节点，推动从下拉/弹出菜单进入新 URL。  
- [ ] 数据记录：在 prompts.jsonl/llm_debug 里落 AXTree 片段、所选 ax_id、执行结果，便于对齐 LLM 决策与 driver 行为。  
- [ ] 验证计划：在 shopadmin 上跑 1-2 轮对比（节点数、unique URL、prompts 日志），检查是否能从 dashboard/menu 进入子页；留一份 run_log+usage 供回归。
