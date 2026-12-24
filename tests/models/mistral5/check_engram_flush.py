#!/usr/bin/env python3
"""Compare corrected port gates against the validation flushed-copy counterfactual oracle.

usage: check_engram_flush.py VALIDATION_DIR CANDIDATE_TRACE [--out REPORT.json]
"""
import json, sys, pathlib as pl
import numpy as np

def lines(path):
    out=[]
    for line in open(path):
        if line.startswith('#') or not line.strip(): continue
        out.append(line.strip())
    return out

def main():
    v=pl.Path(sys.argv[1]); trace=pl.Path(sys.argv[2])
    outpath=pl.Path(sys.argv[4]) if len(sys.argv)>4 and sys.argv[3]=='--out' else None
    n=v/'natural'
    data=list(map(json.loads,open(n/'data')))
    first=data[0]['a']
    old=lines(n/'trace'); new=lines(trace)
    assert len(old)==len(new), (len(old),len(new))
    oracle=np.load(n/'metrics.npz')['flushed']
    def parts(line):
        left,right=line.split('|')
        a=left.split(); b=right.split()
        return a[:3]+a[4:], a[3], b  # fields except gate, gate, donor side
    max_err=0.0; fires=0; oracle_fires=0; mismatches=[]; checked=0
    for i,(a,b) in enumerate(zip(old,new)):
        if i < first: continue
        oa,og,ob=parts(a); na,ng,nb=parts(b)
        if oa!=na or ob!=nb:
            mismatches.append({"row":i,"old":a[:160],"new":b[:160]})
        g=float(ng); of=float(oracle[i])
        max_err=max(max_err, abs(g-of))
        fires += g>0.0; oracle_fires += of>0.0; checked+=1
    report={"rows_total":len(new),"rows_checked":checked,"field_mismatches":len(mismatches),
            "fires":int(fires),"oracle_fires":int(oracle_fires),
            "max_abs_gate_error_vs_flushed":max_err,"mismatch_examples":mismatches[:3]}
    print(json.dumps(report,indent=1))
    if outpath: outpath.write_text(json.dumps(report,indent=1))
    return 0 if not mismatches and max_err<=1e-5 and fires==oracle_fires else 1

if __name__ == '__main__':
    raise SystemExit(main())
