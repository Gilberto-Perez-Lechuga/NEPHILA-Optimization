"""Run a chosen frozen NEPHILA configuration. Defaults to the first documented validation seed."""
import argparse, json
from pathlib import Path
from dataclasses import asdict
from nephila import continuous as c

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["NEPHILA-RBF","NEPHILA-Lite","NEPHILA-Original"], required=True)
    p.add_argument("--function", choices=list(c.BENCHMARKS), required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--all-seeds", action="store_true", help="Use the full 30-seed validation sequence")
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    if a.seed is not None and a.all_seeds: p.error("Choose either --seed or --all-seeds")
    if a.output.exists(): p.error("Choose a new output file")
    frozen=json.loads((Path(__file__).resolve().parents[1]/"configs"/"NEPHILA_Frozen_Configuration.json").read_text())
    seeds=frozen["validation_protocol"]["seeds"][a.function]
    if a.seed is not None: seeds=[a.seed]
    elif not a.all_seeds: seeds=seeds[:1]
    f,lo,hi,optimum=c.BENCHMARKS[a.function]
    rows=[]
    for seed in seeds:
        if a.variant=="NEPHILA-Original":
            cfg=c.NOAConfig()
            res=c.noa_optimize(f,lo,hi,cfg,seed=seed,ablation=c.Ablation())
        else:
            cfg=c.NOAConfig(**frozen["configuration"])
            res=c.noa_optimize_calibrated(f,lo,hi,cfg,seed=seed,ablation=c.Ablation(**frozen["architectures"][a.variant]),**frozen["brownian_parameters"],**frozen["policy_parameters"])
        rows.append({"seed":seed,"best_value":float(res.best_value),"error":float(abs(res.best_value-optimum)),"evaluations":int(res.evaluations),"runtime_sec":float(res.runtime_sec),"best_x":res.best_x.tolist(),"history":res.history.tolist()})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({"variant":a.variant,"function":a.function,"configuration":asdict(cfg),"runs":rows},indent=2))

if __name__=="__main__": main()
