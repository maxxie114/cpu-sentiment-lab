"""Post-fit model-free audit: exact normalized phrase overlap in old witness trees."""
from collections import Counter,defaultdict,deque
from pathlib import Path
from cpu_sentiment import phrase_target_data as prior,phrase_coverage_data as strict,phrase_coverage_cache as cache
from cpu_sentiment.data import canonical,sha256
from cpu_sentiment.research_ordinal import read_fine_train
from cpu_sentiment.research_tree_audit import parse
from cpu_sentiment.scratch_data import key
from cpu_sentiment.util import get_json,put_json,cpu


def main():
    cpu(1);r=Path('..');a=type('A',(),{'out':r/'coverage-run'})()
    cohorts=cache.read_cohorts(a);old,_=prior.prepare(r/'data',r/'candidate',r/'tree-data/tree-a.txt',r/'tree-data/tree-b.txt',Path('configs/repr-prespecified.json'))
    oldroots={strict.old_root(x) for x in old};broad=cohorts['broad'];bkeys={key(x.text) for x in broad}
    def witness(x):
        bits=x.id.split(':');root=':'.join(bits[2:-2])
        if not root.startswith('train:'):raise ValueError('Unexpected broad root id')
        return root
    broadsources={witness(x) for x in broad};oldsel={key(x.text) for x in old}
    fine=read_fine_train(r/'data/sst/stsa.fine.train');lookup=defaultdict(deque)
    for rid,text,grade in fine:lookup[(canonical(text),grade)].append(rid)
    hits=set();witness_overlap=set();c=Counter();overlap_grades=defaultdict(set)
    for line in (r/'tree-data/tree-a.txt').read_text().splitlines():
        node=parse(line);q=lookup[(canonical(' '.join(node.words)),node.label)]
        if not q:raise ValueError('Unmatched tree')
        rid=q.popleft();c['all_matched_roots']+=1
        if rid not in oldroots:continue
        c['old_source_trees']+=1
        def visit(n):
            k=key(' '.join(n.words))
            if k in bkeys:hits.add(k);witness_overlap.add(rid);overlap_grades[k].add(n.label)
            for child in n.children:visit(child)
        visit(node)
    if any(lookup.values()) or c['all_matched_roots']!=8544:raise ValueError('Root multiset mismatch')
    audit=dict(stage='post-fit, post-freeze, post-dev; descriptive and model-free',selected_broad_phrases=len(broad),distinct_broad_witness_roots=len(broadsources),
               old_selected_source_roots=len(oldroots),intersection_selected_broad_vs_old_phrase_keys=len(bkeys&oldsel),
               intersection_broad_vs_old_witness_root_ids=len(broadsources&oldroots),
               broad_phrase_keys_found_anywhere_in_old_source_trees=len(hits),old_source_trees_containing_any_broad_phrase=len(witness_overlap),
               original_test_opened=False,note='Witness roots are disjoint; selected broad phrase texts can occur as other nodes in an old-source tree. Exact normalized keys only; no near-duplicate or test-overlap claim.')
    out=r/'coverage-run/postfit-root-overlap-audit.json'
    if out.exists():
        if get_json(out)!=audit:raise ValueError('Existing post-fit audit differs')
    else:put_json(out,audit)
    import json;print(json.dumps(audit,indent=2));print('audit_sha256',sha256(out))
if __name__=='__main__':main()
