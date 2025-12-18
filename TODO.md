TODO List:

Engineering:
1. Fine-grained robustness: handling graceful shutdown on `Ctrl+C` in the fine-grained exploration stage
2. Display the token cost of all API calls
3. Parallelization

Functionality:
Step 3: How to batch-generate high-quality trajectory data from the graph built through iterations
- How to select nodes and how to formulate high-quality questions
- Verifier: use an API-based LLM to actually complete the task once, collecting the plan + actions
- How to leverage the graph structure: ask similar questions or questions whose answers are on the same page, so that intermediate plan + actions can be reused