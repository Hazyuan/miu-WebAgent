# Auto-login to target sites to obtain authentication cookies
python -m webtraverse.scripts.auto_login \
  --site_list shopping shopping_admin reddit gitlab \
  --auth_folder auth


# Run outward search to build the base node library and outward traversal graph
python -m webtraverse.scripts.run_outward_search \
  --config configs/base_shopping_scriptenv.yaml


# Synthesize tasks based on the outward traversal graph and node library
python -m webtraverse.scripts.synthesize_tasks \
  --graph outputs/shopping_admin_base/base/outward_graph.json \
  --node-dir outputs/shopping_admin_base/base/node_library \
  --model gpt-4o-mini \
  --site-type Shopping \
  --refer-template refer_template.json \
  --insight-k 3