"""Kaggle preflight only. Synthetic text, no benchmark labels or reported metrics."""
import argparse
import gc
import os
from pathlib import Path
import tempfile

from frozen import fit
import engine
import study as s

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    args=parser.parse_args()
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    import torch
    s.require(torch.cuda.is_available(),"No GPU. Select a GPU runtime in Kaggle.")
    print("Synthetic smoke check, no study fit:",torch.cuda.get_device_name(0),flush=True)
    rows=[dict(func=f"   int sample_{i}() {{  \n    return {i};\t\n}}  ",target=i%2) for i in range(12)]
    rows[10]["func"]="int long_test() {\n"+"    /* example */\n"*300+"    return 0;\n}"
    rows[11]["func"]="int plain() { return 0; }\n"
    transforms=dict(s.edits("bigvul"),lf=s.add_lf)
    with tempfile.TemporaryDirectory(prefix="r3-preflight-") as tmp:
        root=Path(tmp)
        snap,_=fit.snapshot_source(args.model,root)
        inputs=(rows,list(range(8)),list(range(8,12)),43,snap,"cuda",root/"smoke_state",transforms)
        scores,info=engine.run(*inputs)
        s.require(info["raw"][2]["cut"],"Long synthetic example should have been truncated")
        for name in transforms:
            s.require(info[name][0]["text_changed"] and info[name][0]["changed"],"Ineffective edit in smoke check: "+name)
            s.require(not info[name][3]["changed"],"The negative control changed")
        gc.collect()
        torch.cuda.empty_cache()
        repeated=engine.run(*inputs)
        s.require(repeated==(scores,info),"The restored fitted checkpoint did not reproduce scores and tokens.")
    print("GPU_CHECK_OK. Synthetic state discarded. No study data used.")

if __name__=="__main__":
    main()

