"""Run one phase of an advisor notebook locally by executing its own code cells with a replaced config cell.
Usage: python run_notebook_phase.py NOTEBOOK CONFIG_JSON   (config keys override the notebook's first code cell)"""
import json, sys
from pathlib import Path
nb_path, cfg_path = Path(sys.argv[1]), Path(sys.argv[2])
nb = json.loads(nb_path.read_text(encoding="utf-8"))
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__main__"}
exec(compile("".join(code_cells[0]["source"]), f"{nb_path.name}:config", "exec"), ns)   # defaults first
for k, v in cfg.items():
    ns[k] = Path(v) if isinstance(v, str) and k not in ("PHASE", "NEAR_METHOD", "EXPECTED_DESIGN_SHA256", "EXPECTED_LOCK_SHA256", "CPU_ACTION") and v else v
for i, c in enumerate(code_cells[1:], 1):
    exec(compile("".join(c["source"]), f"{nb_path.name}:cell{i}", "exec"), ns)
