"""Offline IMDb review inference for standalone research release bundles."""
import argparse
import json
import math
from pathlib import Path

from threadpoolctl import threadpool_limits

from .research_imdb import score_model
from .util import cpu,get_json


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',type=Path,required=True); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--text'); g.add_argument('--file',type=Path); a=p.parse_args()
    text=a.text if a.text is not None else a.file.read_text(); cpu(1)
    with threadpool_limits(limits=1):
        if (a.model/'blend.json').exists():
            c=get_json(a.model/'blend.json')['char_fraction']
            score=float((1-c)*score_model(a.model/'word',[text])[0]+c*score_model(a.model/'char',[text])[0])
        elif (a.model/'model.safetensors').exists():
            from .research_hybrid import score_bundle
            score=float(score_bundle(a.model,[text])[0])
        else:score=float(score_model(a.model,[text])[0])
    print(json.dumps(dict(label='positive' if score>0 else 'negative',margin=score,
                          uncalibrated_probability=1/(1+math.exp(-min(60,max(-60,score)))))))


if __name__=='__main__':main()
