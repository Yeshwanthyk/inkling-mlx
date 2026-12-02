"""Compare completed, matched trial.py files. Emit TSV for log.md."""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("reports", type=Path, nargs="+")
args = ap.parse_args()
rows = [(file, json.loads(file.read_text())) for file in args.reports]
keys = ("tokens", "seed", "effort", "model", "global_kv")
reference = None
manifest = None
for path, run in rows:
    recorded_manifest = run.get("model_manifest_sha256")
    if recorded_manifest:
        if manifest is not None and manifest != recorded_manifest:
            ap.error(f"{path.name} has a different weight manifest")
        manifest = recorded_manifest
    signature = tuple(run[k] for k in keys) + (run.get("output_tokens", 2048),)
    if reference is None:
        reference = signature
    elif signature != reference:
        ap.error(f"{path.name} has a different workload, checkpoint, effort, precision or output budget")
rows.sort(key=lambda pair: (not pair[1].get("passed", False), pair[1].get("memory", {}).get("peak_gb", float("inf"))))
print("file\tpass\tstep\tallocator_MB\tpeak_process_GB\tend_process_GB\tfresh_input_tok_s\tfirst_visible_s\tfollowup_s")
for path, run in rows:
    mem = run.get("memory", {})
    reply = run.get("response", {})
    values = (path.name, run["passed"], run["step"], run["allocator_mb"], mem.get("peak_gb"),
              mem.get("end_gb"), run.get("fresh_input_tok_s"), reply.get("ttft_s"), reply.get("follow_up", {}).get("ttft_s"))
    print("\t".join("—" if v is None else str(round(v, 2)) if isinstance(v, float) else str(v) for v in values))
