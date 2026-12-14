"""Passive measurements scheduled independently of training. No feedback into selection."""
import json
from pathlib import Path
import time
import torch
from tools.liquid.series import SEEDS, B, CD
from tools.liquid.evaluate import P, evaluate

if __name__=="__main__":
    torch.cuda.set_per_process_memory_fraction(.13)
    for arm in ("cap","base","white",*B,*CD):
        for seed in SEEDS:
            tag=f"{arm}-{seed}"
            result=P/"pilots"/tag/"ready.json"
            deadline=time.time()+6*3600
            while not result.exists():
                if time.time()>deadline:raise TimeoutError(tag)
                time.sleep(20)
            weights=Path(json.loads(result.read_text())["checkpoint"])
            evaluate(tag,weights)
            torch.cuda.empty_cache()
