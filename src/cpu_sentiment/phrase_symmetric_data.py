"""Model-free symmetric label/overlap screening of previous paired train phrases."""
import argparse,json
from collections import Counter,defaultdict,deque
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from zipfile import ZipFile
import platform,scipy,torch,numpy,transformers,tokenizers,safetensors,pyarrow

from . import composition_data as tree,phrase_target_data as prior,phrase_target_train as old,phrase_coverage_cache as cache,phrase_coverage_data as original
from .data import canonical,sha256
from .kd_cache import digest
from .repr_data import inputs
from .research_ordinal import read_fine_train
from .research_tree_audit import parse
from .scratch_data import key
from .util import cpu,get_json,put_json
from .instance_transfer import writer,ensure_fit_allowed

SALT='symmetric-source-screen-v1-20261227'
MIN_PER_CLASS=256
MAX_PER_CLASS=512
ROOT=Path('/agent/workspace/recovery')
PRIOR=ROOT/'coverage-run'
EXPECTED={'lock.json':'66573c53da4a6b2be00fcb2a9cb0db52b02bed4ff2a306f613376ded889a5ce1',
          'freeze.json':'e3cc777d2e378eb8e48496011b64aaf0020bf6727581c3bddcc51428d68d513a',
          'cohorts-lock.json':'5620df702ff66e7e68670e3a3ef6d7f67b3a40811213c2591b84907b3a3e3d7b',
          'cohorts.json':'71801c8b63f7d7b25175bbc3ca696008446c23adf0f8f5be2f89df77b74c7a43',
          'teacher-broad.safetensors':'8fda864f1a40231622a4fdb4d4859a9f003cfb13ee60d86f69dab9f25501b5cd',
          'postfit-root-overlap-audit.json':'5a48b48d375c9a4c24ec4a8aacd1a3e43b002338b3cfd6f92ca121f07fd9dbf4',
          'postfit-label-conflict-audit.json':'69f8d1222c4ae4ad405523d92dab96641ecdaaaa3717e7ffe83f6c1b90bbb1a4'}


def runtime():
    if torch.get_num_threads()!=1 or not torch.are_deterministic_algorithms_enabled():raise ValueError('Expected deterministic single-thread CPU runtime')
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__,
                transformers=transformers.__version__,tokenizers=tokenizers.__version__,safetensors=safetensors.__version__,
                pyarrow=pyarrow.__version__,threads=1,deterministic_algorithms=True,device='cpu')


def valid_public_url(url):
    p=urlsplit(url)
    return p.scheme=='https' and p.hostname=='pub.hyperagent.com' and not p.username and not p.password and p.path.startswith('/api/published/')


def broad_root(row):
    fields=row.id.split(':')
    if len(fields)<6 or fields[0]!='coverage':raise ValueError('Wrong broad phrase provenance')
    root=':'.join(fields[2:-2])
    if not root.startswith('train:'):raise ValueError('Wrong broad source root')
    return root


def screen_indices(oldrows,broadrows,grades,old_under_broad,broad_under_old):
    """Filter paired slots without predictions; rank root dedup then balance."""
    if len(oldrows)!=len(broadrows):raise ValueError('Unpaired cohorts')
    if len({broad_root(r) for r in broadrows})!=len(broadrows):raise ValueError('Broad source roots not unique')
    oldroots={original.old_root(r) for r in oldrows};broadroots={broad_root(r) for r in broadrows}
    if oldroots&broadroots:raise ValueError('Witness root overlap')
    counts=Counter();eligible=[]
    for i,(a,b) in enumerate(zip(oldrows,broadrows)):
        if a.label!=b.label:raise ValueError('Paired labels differ')
        ka,kb=key(a.text),key(b.text)
        def clean(k,expected):
            kinds={0 if g<2 else 1 if g>2 else 2 for g in grades.get(k,set())}
            return kinds=={expected}
        if not clean(ka,a.label) or not clean(kb,b.label):counts['excluded_neutral_conflict_or_missing']+=1;continue
        if ka in old_under_broad or kb in broad_under_old:counts['excluded_cross_tree_key']+=1;continue
        eligible.append(i)
    byroot=defaultdict(list)
    for i in eligible:byroot[original.old_root(oldrows[i])].append(i)
    chosen=[]
    for root,indices in sorted(byroot.items()):
        i=min(indices,key=lambda x:digest([SALT,'one-per-root',oldrows[x].id,broadrows[x].id]))
        chosen.append(i)
    counts['eligible_before_root_dedup']=len(eligible);counts['old_root_repeats_removed']=len(eligible)-len(chosen)
    groups={v:sorted([i for i in chosen if oldrows[i].label==v],key=lambda x:digest([SALT,'balance',oldrows[x].id,broadrows[x].id])) for v in (0,1)}
    n=min(len(groups[0]),len(groups[1]),MAX_PER_CLASS)
    info=dict(counts=dict(counts),available_negative=len(groups[0]),available_positive=len(groups[1]),minimum_per_class=MIN_PER_CLASS,
              cap_per_class=MAX_PER_CLASS,selected_per_class=n,feasible=n>=MIN_PER_CLASS)
    if not info['feasible']:return [],info
    selected=sorted(groups[0][:n]+groups[1][:n])
    if len(set(selected))!=2*n or len({original.old_root(oldrows[i]) for i in selected})!=2*n:raise ValueError('Selection duplication')
    return selected,info


def validate_precommit(a):
    if a.out.resolve()!=(ROOT/'matched-run').resolve() or a.out.is_symlink():raise ValueError('Wrong output path')
    tree.validate_inputs(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    cache.base_checks(SimpleNamespace(data=a.data,base=a.base,tree_a=a.tree_a,tree_b=a.tree_b,
                       prior=a.prior,config=a.config,teacher=a.teacher,out=PRIOR))
    for n,h in EXPECTED.items():
        if sha256(PRIOR/n)!=h:raise ValueError('Prior evidence changed: '+n)
    pre=get_json(a.out/'precommit.json');proof=get_json(a.out/'precommit-proof.json')
    if sha256(a.out/'precommit.zip')!=proof['archive_sha256'] or sha256(a.out/'precommit.json')!=proof['identity_sha256']:
        raise ValueError('Precommit package or identity changed')
    if (not proof.get('public_download_verified') or not valid_public_url(proof.get('share_url',''))
        or sha256(a.out/'precommit-public.zip')!=proof['archive_sha256']):raise ValueError('No verified public precommit download')
    with ZipFile(a.out/'precommit.zip') as z:
        if z.read('precommit.json')!=(a.out/'precommit.json').read_bytes():raise ValueError('Published archive and local precommit differ')
    root=Path(__file__).parents[2]
    for n,h in pre['sources'].items():
        if sha256(root/n)!=h:raise ValueError('Precommitted source changed: '+n)
    for n,h in pre['inputs'].items():
        if sha256(ROOT/n)!=h:raise ValueError('Precommitted input changed: '+n)
    if pre['runtime']!=runtime():raise ValueError('Runtime differs from precommit')
    if pre['study']!='symmetric-screen-v1' or pre['selection_salt']!=SALT:raise ValueError('Precommit protocol mismatch')
    return pre


def prepare(a):
    ensure_fit_allowed(a.out);validate_precommit(a)
    p=a.out/'selection.json';sp=a.out/'selection-lock.json'
    if sp.exists():
        binding=get_json(sp)
        if sha256(p)!=binding['sha256']:raise ValueError('Existing selection payload changed')
        print('existing locked selection; skip',flush=True);return
    if p.exists():raise ValueError('Unbound selection evidence; preserve and inspect')
    cohorts=cache.read_cohorts(SimpleNamespace(out=PRIOR));oldrows=cohorts['old'];broad=cohorts['broad']
    if len(oldrows)!=1205 or len(broad)!=1205:raise ValueError('Prior cohort size changed')
    fullold,oa=prior.prepare(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    if oa['selected_sha256']!=old.SELECTION_HASH:raise ValueError('Original old cohort changed')
    oldroots={original.old_root(r) for r in fullold};broadroots={broad_root(r) for r in broad}
    if len(oldroots)!=861 or len(broadroots)!=1205 or oldroots&broadroots:raise ValueError('Source witness roots changed')
    oldkeys={key(r.text) for r in oldrows};broadkeys={key(r.text) for r in broad};targets=oldkeys|broadkeys
    if len(oldkeys)!=1205 or len(broadkeys)!=1205 or oldkeys&broadkeys:raise ValueError('Source selected keys changed')
    _,roots,internal,dev,_,_=inputs(a.data,get_json(a.prior));allowed={r.id for r in roots};held={key(r.text) for r in internal+dev}
    for path in (a.data/'sst/stsa.fine.dev',a.data/'sst/stsa.binary.dev'):
        held.update(key(x.split(maxsplit=1)[1]) for x in path.read_text().splitlines())
    fine=read_fine_train(a.data/'sst/stsa.fine.train');by_norm=Counter((key(text),grade) for _,text,grade in fine);lookup=defaultdict(deque)
    for rid,text,grade in fine:lookup[(canonical(text),grade)].append(rid)
    grades=defaultdict(set);old_under_broad=set();broad_under_old=set();c=Counter()
    for line in a.tree_a.read_text().splitlines():
        node=parse(line);rootkey=key(' '.join(node.words));q=lookup[(canonical(' '.join(node.words)),node.label)]
        if not q:raise ValueError('Canonical text/grade training-root multiset mismatch')
        rid=q.popleft();c['matched_train_roots']+=1
        if by_norm[(rootkey,node.label)]!=1 or rid not in allowed or rootkey in held:continue
        c['eligible_roots']+=1
        def visit(n):
            norm=key(' '.join(n.words))
            if norm in targets:grades[norm].add(n.label)
            if rid in broadroots and norm in oldkeys:old_under_broad.add(norm)
            if rid in oldroots and norm in broadkeys:broad_under_old.add(norm)
            for ch in n.children:visit(ch)
        visit(node)
    if c['matched_train_roots']!=8544 or any(lookup.values()) or c['eligible_roots']!=6039:raise ValueError('Training root eligibility changed')
    selected,summary=screen_indices(oldrows,broad,grades,old_under_broad,broad_under_old)
    result=dict(selection_salt=SALT,indices=selected,old_selected_sha256=cache.rowdigest([oldrows[i] for i in selected]),
      broad_selected_sha256=cache.rowdigest([broad[i] for i in selected]),selected_indices_sha256=digest(selected),
      full_old_witness_roots=len(oldroots),full_broad_witness_roots=len(broadroots),
      old_selected_keys_in_full_broad_trees=len(old_under_broad),broad_selected_keys_in_full_old_trees=len(broad_under_old),
      root_counts=dict(c),**summary,model_predictions_used=False,original_test_opened=False,
      scope='Exact normalized key; eligible train-root occurrences; not near duplicate, not corpus-wide independence.')
    put_json(p,result);put_json(sp,dict(sha256=sha256(p),precommit_sha256=sha256(a.out/'precommit.json'),
      selected_indices_sha256=digest(selected),selection_salt=SALT))
    print(json.dumps(result,indent=2),flush=True)
    if not selected:print('FEASIBILITY GATE FAILED: no model training allowed',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare'])
    for n in ('data','base','tree-a','tree-b','out','prior','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    with writer(a.out):prepare(a)
if __name__=='__main__':main()
