#!/usr/bin/env python3
"""Package audited source and selected inference-only model without corpus or optimizer state."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    subprocess.run(['git','diff','--exit-code','HEAD','--','reports'],check=True)
    names=sorted(set(subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard']).decode().split('\0'))-{''})
    forbidden={'.git','.env','.venv','__pycache__','.pytest_cache','sst','data','datasets','checkpoints'}
    bad_suffix={'.pt','.parquet','.safetensors','.zip','.pyc','.tsv','.pem','.key'}
    src=a.out/'cpu-sentiment-scratch-plus-source.zip'
    weights=a.out/'cpu-sentiment-scratch-plus-model.zip'
    include=['.gitignore','LICENSE','README.md','pyproject.toml','requirements.txt','requirements-scratch-plus.txt']
    directories={'.github','configs','docs','reports','scripts','src','tests'}
    with ZipFile(src,'w',ZIP_DEFLATED,compresslevel=7) as z:
        for name in names:
            f=Path(name)
            if name not in include and f.parts[0] not in directories:
                raise ValueError(f'Unexpected path for source ZIP: {name}')
            if f.is_symlink() or set(f.parts)&forbidden or f.suffix.lower() in bad_suffix:
                raise ValueError(f'Refusing to package {name}')
            z.write(f,'cpu-sentiment-scratch-plus/'+name)
    freeze_path=a.run/'freeze.json'
    f=json.loads(freeze_path.read_text())
    s=f['selection']; m=s['dev']; bundle=Path(s['bundle'])
    model_card=f'''# CPU Sentiment Lab — scratch_plus_v1

A CPU-only binary English movie-review sentiment classifier. The **{s['parameters']:,}** parameters of the Transformer were initialized randomly for this study; no pretrained embeddings, pseudo-labels, teacher or inference API. This is a single encoding model, not an ensemble.

Frozen selection: median-ranked dev seed **{s['seed']}**, recipe **{s['recipe']}**, best checkpoint at **{s['phase']}** phase epoch **{s['epoch']}**. Dev accuracy **{m['accuracy']:.2%}** ({m['correct']}/{m['n']}), dev macro-F1 **{m['macro_f1']:.2%}**. See the source ZIP for all seed scores, confidence limits, histories, and measurement scope. Freeze SHA-256: `{digest(freeze_path)}`.

Run from the source repository after installing `requirements.txt`:

```sh
PYTHONPATH=src python -m cpu_sentiment.cli --threads 2 chat --model /path/to/unzipped/model --text 'I liked the acting.'
```

Probabilities are **uncalibrated**. No neutral class. Not intended for decisions about people, document moderation, or broad general-purpose sentiment. Long input is truncated to 48 tokens; unknown words share UNK. Sarcasm, contrast, domain shift, and nuanced/mixed sentiment may fail; these are expected risks, not hand-labeled error categories in this study.
'''
    audit=json.loads((a.run/'data-audit.json').read_text())
    dc=f'''# Scratch Plus data card

This bundle contains weights, vocabulary, frozen metrics and metadata; it contains no raw corpus.

- Original full sentences: Stanford SST, binary filtering from the [pinned mirror](https://github.com/harvardnlp/sent-conv-torch/tree/d61ded09c99c0199d8c5bca946cd65864de2b296/data). The original 872 examples remained the dev split. A deduplicated 6,911-row root set was used for the matched control and consolidation.
- Extra human labels: [the published StanfordNLP SST-2 train shard]({audit['source_url']}), SHA-256 `{audit['source_sha256']}`. Raw official train: 67,349 rows. After merging with original roots, effective train: {audit['expanded']['n']:,} rows, {audit['expanded']['negative']:,} negative and {audit['expanded']['positive']:,} positive. The audit removed {audit['duplicate_rows_removed']:,} duplicates, {audit['conflict_rows']} conflicting rows and zero exact normalized dev-text overlaps. No dev labels were used for targets or vocab selection. The selected vocabulary was fit on expanded train only.
- The official shard mixes phrases and full sentences and does not identify parent trees. Exact overlap checking does not rule out related phrases, near-duplicates or common ancestry. No global phrase file, GLUE dev or GLUE test shard was used. The historical original test was read once after freeze under the optional secondary protocol and preserves the two historically known train–test duplicate groups. Expanded train/test overlap was not separately audited.
- The [pinned dataset card](https://huggingface.co/datasets/stanfordnlp/sst2/blob/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/README.md) marks the license unknown. See the [original Stanford project](https://nlp.stanford.edu/sentiment/) and review applicable terms before corpus redistribution or production use. The code license does not license the corpus.
''' 
    with ZipFile(weights,'w',ZIP_DEFLATED,compresslevel=7) as z:
        for name,d in sorted(f['bundle_sha256'].items()):
            if name not in {'model.json','vocab.json','model.safetensors'} or digest(bundle/name)!=d:
                raise ValueError(f'Frozen bundle mismatch for {name}')
            z.write(bundle/name,'model/'+name)
        z.writestr('MODEL_CARD.md',model_card)
        z.writestr('DATA_CARD.md',dc)
        for name in ('data-audit.json','freeze.json','secondary.json'):
            if (a.run/name).exists():
                z.write(a.run/name,name)
    for p in (src,weights):
        with ZipFile(p) as z:
            if z.testzip() is not None: raise ValueError(f'Archive CRC verification failed: {p.name}')
    (a.out/'SHA256SUMS.txt').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in (src,weights)))


if __name__=='__main__':
    main()
