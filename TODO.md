TODO List:

Engineering:
1. Fine-grained robustness: handling graceful shutdown on `Ctrl+C` in the fine-grained exploration stage
2. Display the token cost of all API calls
3. Resume Function


Functionality:
Step 3: How to batch-generate high-quality trajectory data from the graph built through iterations
- How to select nodes and how to formulate high-quality questions
- Verifier: use an API-based LLM to actually complete the task once, collecting the plan + actions
- How to leverage the graph structure: ask similar questions or questions whose answers are on the same page, so that intermediate plan + actions can be reused



- Information Seeking: web tasks 的形式是一个 Question-Answer pair；给定 start url，agent 需要正确导航到 target url (or called the end url) 才可以捕捉 / 获得能够回答 Question 的关键信息。值得注意的是，Information Seeking 的问题答案所需要的关键信息可能不在同一个 nodes 内部
- Site Navigation: 要求一个以到达特定版块/页面为终点的目标，但是任务本身的描述需要符合日常情景和生活，不能做无意义的导航
- Content & Configuration Operation: 这种 web tasks 中包含 `确认` `输入` `提交` `设置` 等动作，一般生成可执行的创建/更新/配置指令（如修改设置、添加商品、发布内容、更新状态等等）