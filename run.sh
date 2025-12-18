# Auto-login to target sites to obtain authentication cookies
python -m webtraverse.scripts.auto_login \
  --site_list shopping shopping_admin reddit gitlab \
  --auth_folder auth


# Run outward search to build the base node library and outward traversal graph
python -m webtraverse.scripts.run_outward_search \
  --config configs/base_shopping_scriptenv.yaml

# Rebuild the node library to ensure consistency
python -m webtraverse.scripts.rebuild_from_node_library \
  --node-dir outputs/shopping_base/base/node_library \
  --output-dir outputs/shopping_base/base


python -m webtraverse.scripts.run_fine_grained_stage \
  --config configs/fine_grained_shopping_scriptenv.yaml


python -m webtraverse.scripts.run_iterative \
  --config configs/shopping_scriptenv_iter.yaml


# Synthesize tasks based on the outward traversal graph and node library
python -m webtraverse.scripts.synthesize_tasks \
  --graph outputs/shopping_admin_base/base/outward_graph.json \
  --node-dir outputs/shopping_admin_base/base/node_library \
  --model gpt-4o-mini \
  --site-type Shopping \
  --refer-template refer_template.json \
  --insight-k 3