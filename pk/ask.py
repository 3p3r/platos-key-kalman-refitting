"""Compare a local answer adapter against the frozen student on one question."""
import argparse
from pathlib import Path

from .engine import Engine
from .late_common import check
from .late_eval import Adapted, greedy
from .late_format import read
from .limits import GPU
from .popqa import PREFIX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("question")
    parser.add_argument("--short",action="store_true",help="Drop the two generic examples.")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--selective",action="store_true",help="Enable the adapter above its fixed threshold.")
    route.add_argument("--detector",type=Path,help="Use a matched block 7 detector and first-token gate.")
    args = parser.parse_args()
    check(not GPU, "Local CPU pilot only")
    check(args.question and "\n" not in args.question and len(args.question)<1000,"One short question")
    a,b = read(args.adapter)
    engine = Engine("S")
    query = ("Q: " if args.short else PREFIX)+args.question+"\nA:"
    ids = engine.tok.encode(query,add_special_tokens=False)
    check(len(ids)<=244,"Please use a shorter question")
    print("Question  ", args.question)
    original = greedy(engine,ids)["line"].strip()
    print("Original  ", original)
    mlp = engine.blocks[-1].mlp
    layer = Adapted(mlp.down_proj,a,b)
    if args.detector:
        from safetensors.numpy import load_file
        from .late_address import identify, decisions
        scores,boosts,_ = identify(engine,ids,layer,load_file(str(args.detector)))
        active = decisions(scores,boosts)
        print("Detector  ", "on" if active else "off")
        if not active:
            print("Selective ",original)
            return
    if args.selective:
        from .late_gate import measure, THRESHOLD
        score = measure(engine,ids,layer)
        print("Gate      ", round(score,2), "on" if score>=THRESHOLD else "off")
        if score < THRESHOLD:
            print("Selective ",original)
            return
    mlp.down_proj = layer
    print("Adapter   ", greedy(engine,ids)["line"].strip())


if __name__=="__main__":
    main()
