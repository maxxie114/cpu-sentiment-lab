"""Post-run canonical-root, witness-path and final-RNG checks; train data only."""
from collections import Counter,defaultdict,deque
from pathlib import Path
import platform,sys,torch,scipy
from cpu_sentiment import composition_data as tree,phrase_coverage_cache as cache,phrase_coverage_data as strict,phrase_target_data as prior
from cpu_sentiment.data import canonical,sha256
from cpu_sentiment.research_ordinal import read_fine_train
from cpu_sentiment.research_tree_audit import parse
from cpu_sentiment.scratch_data import key
from cpu_sentiment.util import cpu,get_json,put_json


def main():
    cpu(1);r=Path('..');data=r/'data';base=r/'candidate';ta=r/'tree-data/tree-a.txt';tb=r/'tree-data/tree-b.txt';cfg=Path('configs/repr-prespecified.json')
    tree.validate_inputs(data,base,ta,tb,cfg)
    class A:out=r/'coverage-run'
    rows=cache.read_cohorts(A())['broad'];previous,_=prior.prepare(data,base,ta,tb,cfg);oldroots={strict.old_root(x) for x in previous};oldkeys={key(x.text) for x in previous}
    witnesses={}
    for row in rows:
        p=row.id.split(':');root=':'.join(p[2:-2]);grade=int(p[-2]);path=p[-1]
        if root in witnesses or root in oldroots or key(row.text) in oldkeys:raise ValueError('Root or phrase exclusion failed')
        witnesses[root]=(row,grade,path)
    fine=read_fine_train(data/'sst/stsa.fine.train');lookup=defaultdict(deque)
    for rid,text,grade in fine:lookup[(canonical(text),grade)].append((rid,text))
    c=Counter();seen=set()
    for line in ta.read_text().splitlines():
        node=parse(line);raw=' '.join(node.words);q=lookup[(canonical(raw),node.label)]
        if not q:raise ValueError('Canonical text+grade match failed')
        rid,fine_text=q.popleft();c['matched']+=1
        if raw!=fine_text:
            c['raw_strings_differ']+=1
            if raw.casefold()==fine_text.casefold():c['casefold_only_difference']+=1
        if rid not in witnesses:continue
        row,grade,path=witnesses[rid];parts=path.split('.')
        if parts[0]!='n':raise ValueError('Bad witness path')
        for k in parts[1:]:node=node.children[int(k)]
        if ' '.join(node.words)!=row.text or node.label!=grade or (0 if grade<2 else 1 if grade>2 else -1)!=row.label:raise ValueError('Witness text or label mismatch')
        seen.add(rid)
    if c['matched']!=8544 or any(lookup.values()) or len(seen)!=1205:raise ValueError('Incomplete root or witness check')
    rng={}
    for seed in (461,467):
        states=[]
        for arm in ('old','broad'):
            folder=r/'coverage-run/arms'/f'{arm}-{seed}'/'checkpoints/step-0038';meta=get_json(folder/'checkpoint.json')
            if sha256(folder/'state.pt')!=meta['sha256']:raise ValueError('Checkpoint digest mismatch')
            states.append(torch.load(folder/'state.pt',map_location='cpu',weights_only=True))
        rng[str(seed)]={'pre_forward_traces_equal':states[0]['rng_trace']==states[1]['rng_trace'],
                        'final_post_update_rng_equal':torch.equal(states[0]['rng'],states[1]['rng'])}
        if not all(rng[str(seed)].values()):raise ValueError('RNG mismatch')
    audit={'stage':'post-fit post-freeze post-dev read-only audit','root_matching':'canonicalized root text plus grade, preserving exact multiset counts',
           'canonicalization':'Unicode NFKC, casefold, bracket normalization and collapsed whitespace',
           'matched_train_roots':c['matched'],'raw_root_strings_different':c['raw_strings_differ'],'raw_differences_resolved_by_casefold_only':c['casefold_only_difference'],
           'broad_witness_paths_checked':len(seen),'rng_checks':rng,'scipy_version_observed_postrun':scipy.__version__,
           'python_version_observed_postrun':platform.python_version(),'original_test_opened':False,
           'limitations':'SciPy version was not included in the original lock runtime metadata; post-run version and deterministic reconstruction do not establish an independently protected pre-run pin. CSR may reorder graph edges.'}
    out=r/'coverage-run/postfit-canonical-rng-audit.json'
    if out.exists():
        if get_json(out)!=audit:raise ValueError('Prior audit differs')
    else:put_json(out,audit)
    import json;print(json.dumps(audit,indent=2));print('audit_sha256',sha256(out))
if __name__=='__main__':main()
