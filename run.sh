# Auto-login to target sites to obtain authentication cookies
python -m webtraverse.scripts.auto_login \
  --site_list shopping shopping_admin reddit gitlab \
  --auth_folder auth


# Run iterative exploration with ScriptEnv driver
python -m webtraverse.scripts.run_iterative \
  --config configs/shopping_scriptenv_iter.yaml \
  --set run.driver.mode=scriptenv \
  --set run.driver.storage_state="/Users/houshuyang/Desktop/Muhan Lab/miu-WebAgent/auth/shopping_state.json" \
  --set run.stages.0.explore.concurrency=8 \
  --set run.stages.1.explore.concurrency=8


# Rebuild the node library to ensure consistency
python -m webtraverse.scripts.rebuild_from_node_library \
  --node-dir outputs/shopping_base/base/node_library \
  --output-dir outputs/shopping_base/base


# Synthesize tasks based on the outward traversal graph and node library
python -m webtraverse.scripts.run_iterative \
  --config configs/task_synthesis_shop_atomic.yaml