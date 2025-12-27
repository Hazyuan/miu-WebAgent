
# 🏗️ Stage 3: "Plan & Think" SFT Synthesis Pipeline

> **Objective:** A modular SFT data synthesis pipeline driven by two cognitive agent roles:
> 1. **PlanSynthesizer (Macro Agent):** Reverse-engineers the **Global Plan** from the full trajectory.
> 2. **ThoughtSynthesizer (Micro Agent):** Generates the **Thought (Reasoning)** and action for each step based on the plan.
> **Architecture:** Strategy Pattern with Abstract Base Classes (ABCs) located in `src/webtraverse/agents`.
> 
> 

## 📂 1. Directory Structure (Agents Layer)

Place the synthesis logic where it belongs: inside the `agents` module, as they are essentially LLM-driven agents.

* [x] **Create Sub-package**: `src/webtraverse/agents/synthesis/`
* *Rationale:* Keeps the main `agents/` folder clean while grouping synthesis-specific logic.
* `__init__.py`: Expose the synthesizer classes.
* `base.py`: Abstract Base Classes (Interfaces).
* `planning.py`: Implementations for "Composite" Mode (Tier 2 - Vibe & Planning).
* `atomic.py`: Implementations for "Atomic" Mode (Tier 1 - Single Step).



## 🧬 2. Base Classes (The Interface)

Define the contract in `src/webtraverse/agents/synthesis/base.py`.

* [x] **Class `BasePlanSynthesizer**`:
* **Role**: The "Architect Agent". Looks at the completed history to hallucinate the goal.
* `__init__(self, config: Dict, llm: LLM)`
* `run(self, trace_summary: str, metadata: Dict) -> Dict`
* *Contract*: Must return `{'task': str, 'global_plan': List[str], 'persona': str}`.


* [x] **Class `BaseThoughtSynthesizer**`:
* **Role**: The "Executor Agent". Looks at the current state to reason.
* `__init__(self, config: Dict, llm: LLM)`
* `run(self, plan_context: Dict, obs: str, action: Dict, history: List) -> Dict`
* *Contract*: Must return `{'current_plan_step': str, 'thought': str, 'action_instruction': str}`.



## 🧠 3. Strategies (Implementations)

Implement the logic in `src/webtraverse/agents/synthesis/`.

### A. The Planning Strategy (Composite/Tier 2)

* [x] **File**: `src/webtraverse/agents/synthesis/planning.py`
* **Class `CompositePlanSynthesizer**` (Inherits Base):
* **Input**: Full Trace + Vibe Config (Few-shot).
* **Prompt Logic**: "Reverse-engineer the user's **Global Plan** (3-5 steps)."
* **Output**: Structured Plan + Persona.


* **Class `CompositeThoughtSynthesizer**` (Inherits Base):
* **Input**: Global Plan + History + Obs.
* **Prompt Logic**: "You are [Persona]. Plan is [Plan]. **Think**: Which step is active? Why this action?"
* **Output**: JSON with `current_plan_step` and `thought`.





### B. The atomic Strategy (Atomic/Tier 1)

* [x] **File**: `src/webtraverse/agents/synthesis/atomic.py`
* **Class `AtomicSynthesizer`** (Single class):
* **Input**: Obs + Action Element (+ optional history, URL/prev_action).
* **Prompt Logic**: One-shot atomic synthesis: infer single-step task/persona/global_plan and produce thought + low_level_instruction + action.
* **Output**: JSON containing task/persona/global_plan/is_success + current_plan_step/observation_summary/thought/low_level_instruction/action.





### C. (Future) Custom Extensions

* *Note:* To add a "Failure Analysis" mode, create `src/webtraverse/agents/synthesis/failure.py` and inherit from the Base classes.

## 🧾 3.5 Prompt Management (explicit)

Keep prompts first-class and consistent with the existing `PromptManager`.

* [x] Add prompt templates under `src/webtraverse/prompts/templates/`:
  * `plan_synthesis.json`, `thought_synthesis.json`, `atomic_synthesis.json` (JSON-based prompt configs with few-shot).
  * Keep them builder-friendly (JSON-only outputs; slots for vibe, examples, trace bullets, plan, history, ax excerpt, ground-truth action).
* [x] Extend `PromptManager` to load these templates and expose builders (e.g., `plan_synthesis`, `thought_synthesis`); allow overrides via `prompts_dir`/`prompt_overrides` like existing stages.
* [x] Agents receive a `PromptManager` (or a tiny `SynthesisPromptProvider`) instead of hardcoded strings, so CLI/StageRunner can swap prompt roots per site/domain.
* [ ] Add config knobs in `task_synthesis` stage: `prompts.prompts_dir`, `prompts.prompt_overrides`, `prompts.prompt_site`, `prompts.prompt_style` (optional style tag to choose variant), with sane defaults matching current prompt system.  
  - 已支持 prompts_dir/prompt_overrides/prompt_site；prompt_style 未实现。
* [ ] Add unit smoke tests for the two new builders to ensure placeholders render and JSON-only guidance is preserved.

## 🛠️ 4. Data Utilities (Sampling)

Logic to prepare data for the agents.

* [x] **Update `src/webtraverse/io/task_synthesis_loader.py`**
* **Function**: `load_and_sample(..., mode="composite"|"atomic")`
* **Composite Mode**:
* Reconstructs full trajectories (Root -> Leaf).
* Filters by depth (e.g., min 3, max 10 steps).


* **Atomic Mode**:
* Iterates all edges independently.
* Provides context-free (Obs, Action) pairs.
  - 已实现：`load_graph` / `load_node_library` / `sample_composite_paths` / `iter_atomic_edges`（尚未封装为 `load_and_sample` 统一入口）。





## 🚀 5. Pipeline Stage (Orchestration)

The stage runner acts as the **Factory**, instantiating the right Agent strategy based on config.

* [x] **Update `src/webtraverse/pipeline/task_synthesis.py`**
* **Config Schema**:
```yaml
stage:
  kind: task_synthesis
  # Strategy Selection (Python Class Paths)
  plan_agent: "src.webtraverse.agents.synthesis.planning.CompositePlanSynthesizer"
  thought_agent: "src.webtraverse.agents.synthesis.planning.CompositeThoughtSynthesizer"

  # Runtime Config
  agent_config:
     depth_range: [3, 10]
     vibe_config_path: "configs/vibe_config.json"

```


* **Execution Flow**:
1. **Load Agents**: Dynamically import and instantiate the `PlanSynthesizer` and `ThoughtSynthesizer` classes specified in YAML.
2. **Macro Phase (Plan)**:
* For each sampled trajectory:
* `plan_data = plan_agent.run(full_trace)`


3. **Micro Phase (Think)**:
* For each step in trajectory:
* `sft_frame = thought_agent.run(plan_data, obs, action)`


4. **Save**: Write to `outputs/<run_id>/task_synthesis/sft_dataset.jsonl`.
  - 现有输出：`plans.jsonl` / `steps.jsonl` / `trajectories_sft.jsonl` / `usage.json`（未生成 `sft_dataset.jsonl`）。





## ✅ 6. Validation

* [ ] **Unit Test**: Create `tests/agents/test_synthesis_agents.py` to verify the Base Classes contract.
* [ ] **Integration Check**: Verify that `CompositeThoughtSynthesizer` correctly receives the `global_plan` generated by `CompositePlanSynthesizer`.

---

## 🔍 7. Debug & Verification (shopadmin configs)

- 配置覆盖
  - [ ] 使用 `configs/task_synthesis/task_synthesis_shopadmin.yaml` 跑 composite 流：确认 `plan/persona/global_plan/is_success` 字段完整且与模板字段一致；检查 thought 帧中的 `action_template/selector/target_url/ax_id` 对齐 node_library/meta。
  - [ ] 使用 `configs/task_synthesis/task_synthesis_shopadmin_atomic.yaml` 跑 atomic 流：核对 edge 级样本数量、动作字段完整性（action_type/selector/target/url/ax_id），确认无缺失。
- Prompt 采样与留档
  - [ ] `plan_synthesis`：采样若干输入（trace_summary + final_hint + vibe/domain）及模型输出 JSON，保留样例以便调参。
  - [ ] `thought_synthesis`：采样若干输入（plan_context + obs 摘要 + action + history）及输出 JSON，检查 `current_plan_step/observation_summary/thought/low_level_instruction/action`。
  - [ ] `sft_training_input`：基于上游 plan/thought 产物，生成标签化输出 `<global_plan>...` `<current_plan_step>...` `<thought>...` `<action>```...```</action>`，留样例用于审阅。
- SFT 打包
  - [ ] 在 pipeline 追加导出器：将 `plans.jsonl` + `steps.jsonl` 拼装为 SFT 样本，按 `sft_training_input` 模板输出 user prompt，assistant 输出结构化标签（含 fenced action）；可参考 SynthAgent 打包方式（messages 数组 + 可选 images）。
  - [ ] 长度/质量检查：token 估算截断（参考 SynthAgent cutoff_len/image_len），过滤超长或缺字段样本，统计保留数。
- 产物审阅
  - [ ] 手工抽查：plan 10 条，thought 20 条，SFT 10 条，验证 plan-step 对齐、动作合理性、标签格式正确（无多余文本）。
