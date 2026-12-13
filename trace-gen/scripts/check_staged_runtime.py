import json
import os
import sys
import time
from pathlib import Path

start = time.monotonic()
import torch
import transformers
import verl
import ray
import vllm

elapsed = time.monotonic() - start
root = Path(os.environ["TB1_LOCAL_ROOT"]) / "env"
assert Path(sys.prefix) == root
for module in (torch, transformers, verl, ray, vllm):
    assert str(Path(module.__file__).resolve()).startswith(str(root)), module.__file__
assert torch.__version__.startswith("2.7.1")
assert transformers.__version__ == "4.55.4" and vllm.__version__ == "0.10.0"
record = dict(
    import_seconds=elapsed,
    prefix=sys.prefix,
    torch=torch.__version__,
    transformers=transformers.__version__,
    vllm=vllm.__version__,
    stage_seconds=os.environ["TB1_STAGE_SECONDS"],
)
output = (
    Path(os.environ["TB1_FULL_RUN"]) / "runtime.json"
    if os.environ.get("TB1_FULL_RUN")
    else Path("runtime/import-check.json")
)
output.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record), flush=True)
assert elapsed < 120, "Staged runtime imports still too slow; do not spend GPUs yet"
