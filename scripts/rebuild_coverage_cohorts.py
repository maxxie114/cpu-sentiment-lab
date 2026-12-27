"""Rebuild private train-phrase cohort JSON from pinned train inputs, never overwriting."""
import argparse
from pathlib import Path
from cpu_sentiment import phrase_coverage_cache as c,phrase_coverage_reduced as r,phrase_target_data as p,phrase_target_train as t
from cpu_sentiment.data import sha256
from cpu_sentiment.util import cpu,put_json,get_json


def main():
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);a.add_argument('--evidence',type=Path,default=Path('../coverage-run'))
    a=a.parse_args();cpu(1)
    if a.output.exists() or a.output.is_symlink():raise ValueError('Refusing to overwrite output')
    evidence=get_json(a.evidence/'cohorts-lock.json');data=Path('../data');base=Path('../candidate');ta=Path('../tree-data/tree-a.txt');tb=Path('../tree-data/tree-b.txt');prior=Path('configs/repr-prespecified.json')
    if sha256(Path(r.__file__))!=c.REDUCED_CODE:raise ValueError('Selection source mismatch')
    broad,audit=r.prepare(data,base,ta,tb,prior)
    if not audit['feasible'] or audit['selected_sha256']!=c.SELECT or audit['old_reduced_sha256']!=c.OLD:raise ValueError('Cannot reproduce reduced selection')
    old,oa=p.prepare(data,base,ta,tb,prior)
    if oa['selected_sha256']!=t.SELECTION_HASH:raise ValueError('Archived selection mismatch')
    old=old[:137]+old[138:]
    if c.rowdigest(old)!=c.OLD:raise ValueError('Old reduced selection mismatch')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    put_json(a.output,dict(old=c.rowdata(old),broad=c.rowdata(broad)))
    if sha256(a.output)!=evidence['sha256']:raise ValueError('Rebuilt cohort payload hash differs; preserve for inspection')
    print('Rebuilt private train-cohort file matches its prior frozen digest')
if __name__=='__main__':main()
