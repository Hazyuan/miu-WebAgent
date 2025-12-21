
# 🏗️ Stage 3: "Plan & Think" SFT Synthesis Pipeline

> **Objective:** A modular SFT data synthesis pipeline driven by two cognitive agent roles:
> 1. **PlanSynthesizer (Macro Agent):** Reverse-engineers the **Global Plan** from the full trajectory.
> 2. **ThoughtSynthesizer (Micro Agent):** Generates the **Thought (Reasoning)** and action for each step based on the plan.
> **Architecture:** Strategy Pattern with Abstract Base Classes (ABCs) located in `src/webtraverse/agents`.
> 
> 

## 📂 1. Directory Structure (Agents Layer)

Place the synthesis logic where it belongs: inside the `agents` module, as they are essentially LLM-driven agents.

* [ ] **Create Sub-package**: `src/webtraverse/agents/synthesis/`
* *Rationale:* Keeps the main `agents/` folder clean while grouping synthesis-specific logic.
* `__init__.py`: Expose the synthesizer classes.
* `base.py`: Abstract Base Classes (Interfaces).
* `planning.py`: Implementations for "Composite" Mode (Tier 2 - Vibe & Planning).
* `atomic.py`: Implementations for "Atomic" Mode (Tier 1 - Single Step).



## 🧬 2. Base Classes (The Interface)

Define the contract in `src/webtraverse/agents/synthesis/base.py`.

* [ ] **Class `BasePlanSynthesizer**`:
* **Role**: The "Architect Agent". Looks at the completed history to hallucinate the goal.
* `__init__(self, config: Dict, llm: LLM)`
* `run(self, trace_summary: str, metadata: Dict) -> Dict`
* *Contract*: Must return `{'task': str, 'global_plan': List[str], 'persona': str}`.


* [ ] **Class `BaseThoughtSynthesizer**`:
* **Role**: The "Executor Agent". Looks at the current state to reason.
* `__init__(self, config: Dict, llm: LLM)`
* `run(self, plan_context: Dict, obs: str, action: Dict, history: List) -> Dict`
* *Contract*: Must return `{'current_plan_step': str, 'thought': str, 'action_instruction': str}`.



## 🧠 3. Strategies (Implementations)

Implement the logic in `src/webtraverse/agents/synthesis/`.

### A. The Planning Strategy (Composite/Tier 2)

* [ ] **File**: `src/webtraverse/agents/synthesis/planning.py`
* **Class `CompositePlanSynthesizer**` (Inherits Base):
* **Input**: Full Trace + Vibe Config (Few-shot).
* **Prompt Logic**: "Reverse-engineer the user's **Global Plan** (3-5 steps)."
* **Output**: Structured Plan + Persona.


* **Class `CompositeThoughtSynthesizer**` (Inherits Base):
* **Input**: Global Plan + History + Obs.
* **Prompt Logic**: "You are [Persona]. Plan is [Plan]. **Think**: Which step is active? Why this action?"
* **Output**: JSON with `current_plan_step` and `thought`.





### B. The atomic Strategy (Atomic/Tier 1)

* [ ] **File**: `src/webtraverse/agents/synthesis/atomic.py`
* **Class `AtomicPlanSynthesizer**` (Inherits Base):
* **Logic**: Returns a null plan or simple "Follow instructions" task. Used when we only train UI navigation.


* **Class `AtomicThoughtSynthesizer**` (Inherits Base):
* **Input**: Obs + Action Element (No History).
* **Prompt Logic**: "Describe this UI action as a precise command (e.g., 'Click the blue Submit button')."
* **Output**: `thought` focuses purely on visual element identification.





### C. (Future) Custom Extensions

* *Note:* To add a "Failure Analysis" mode, create `src/webtraverse/agents/synthesis/failure.py` and inherit from the Base classes.

## 🧾 3.5 Prompt Management (explicit)

Keep prompts first-class and consistent with the existing `PromptManager`.

* [ ] Add prompt templates under `src/webtraverse/prompts/templates/`:
  * `plan_synthesis.txt` (for PlanSynthesizer) and `thought_synthesis.txt` (for ThoughtSynthesizer), mirroring the Storyteller/Actor wording.
  * Keep them builder-friendly (JSON-only outputs; slots for vibe, examples, trace bullets, plan, history, ax excerpt, ground-truth action).
* [ ] Extend `PromptManager` to load these templates and expose builders (e.g., `plan_synthesis`, `thought_synthesis`); allow overrides via `prompts_dir`/`prompt_overrides` like existing stages.
* [ ] Agents receive a `PromptManager` (or a tiny `SynthesisPromptProvider`) instead of hardcoded strings, so CLI/StageRunner can swap prompt roots per site/domain.
* [ ] Add config knobs in `task_synthesis` stage: `prompts.prompts_dir`, `prompts.prompt_overrides`, `prompts.prompt_site`, `prompts.prompt_style` (optional style tag to choose variant), with sane defaults matching current prompt system.
* [ ] Add unit smoke tests for the two new builders to ensure placeholders render and JSON-only guidance is preserved.

## 🛠️ 4. Data Utilities (Sampling)

Logic to prepare data for the agents.

* [ ] **Update `src/webtraverse/io/task_synthesis_loader.py**`
* **Function**: `load_and_sample(..., mode="composite"|"atomic")`
* **Composite Mode**:
* Reconstructs full trajectories (Root -> Leaf).
* Filters by depth (e.g., min 3, max 10 steps).


* **Atomic Mode**:
* Iterates all edges independently.
* Provides context-free (Obs, Action) pairs.





## 🚀 5. Pipeline Stage (Orchestration)

The stage runner acts as the **Factory**, instantiating the right Agent strategy based on config.

* [ ] **Update `src/webtraverse/pipeline/task_synthesis.py**`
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





## ✅ 6. Validation

* [ ] **Unit Test**: Create `tests/agents/test_synthesis_agents.py` to verify the Base Classes contract.
* [ ] **Integration Check**: Verify that `CompositeThoughtSynthesizer` correctly receives the `global_plan` generated by `CompositePlanSynthesizer`.
