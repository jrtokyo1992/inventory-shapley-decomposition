"""Source-level smoke test for V5 plotting changes. No Streamlit runtime required."""
from pathlib import Path
import ast
src=Path(__file__).with_name('policy_simulation_page.py').read_text()
tree=ast.parse(src)
names={node.name for node in tree.body if isinstance(node,ast.FunctionDef)}
assert {'performance_distribution','historical_window_bars','show_policy_simulation'}.issubset(names)
assert "len(values) < 10" in src
assert "mark_circle" in src and "mark_bar" in src
assert "Performance over historical test windows" in src
assert "historical_window_bars(summary)" in src
assert "sim_results" in src
assert "mark_line(point=True)" not in src
print('V5 plotting smoke tests passed')
