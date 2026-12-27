"""Lock model-free 1205-phrase cohorts then cache teacher logits for train only."""
import argparse,os,time
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from . import composition_data as tree,phrase_target_data as prior,phrase_target_train as train,phrase_coverage_reduced as reduced
from .data import Row,sha256
from .kd_cache import ASSETS,REVISION,digest,load_teacher,predict,teacher_tokens
from .model import load_bundle
from .util import cpu,get_json,put_json
from .instance_transfer import writer,ensure_fit_allowed

SELECT='e0d5fc1a94a2f5e4bbce271a08e1064083a3918020efc18eadcf9f585f819975'
OLD='2296f4f4733488ab9a2553389fc4184a4906676bf9f1584a7a718d011fd10ce8'
REDUCED_CODE='3b7f5b1269c0bb6364cb6625719eb11a0bd65a6f7d48170ed5a347a3878dff03'
STRICT_AUDIT='29513d0ddcf11935d4373c7265419928f1875a0195d8d02ecb7f227c17611afb'
AMENDED_AUDIT='28a54edc4ee87ade191f144f52427f6315bb3fd208158835eb5c71c5d8091a40'
DESIGN='92673a5b7364d4392a4ea633c123b35a6fe76d93d43f5a745fe32dca3781ef05'


def base_checks(a):
    if a.out.resolve()!=Path('/agent/workspace/recovery/coverage-run').resolve() or a.out.is_symlink():raise ValueError('Unexpected output root')
    tree.validate_inputs(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    if a.config.is_symlink() or sha256(a.config)!=train.CONFIG_HASH:raise ValueError('Config changed')
    if sha256(Path(reduced.__file__))!=REDUCED_CODE:raise ValueError('Selection source changed')
    if sha256(a.out/'feasibility.json')!=STRICT_AUDIT or sha256(a.out/'amended-feasibility.json')!=AMENDED_AUDIT:raise ValueError('Prior feasibility evidence changed')
    design=Path(__file__).parents[2]/'docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md'
    if sha256(design)!=DESIGN:raise ValueError('Reduced design changed')
    if a.teacher.resolve()!=Path('/agent/workspace/recovery/teacher').resolve() or a.teacher.is_symlink():raise ValueError('Wrong teacher')
    tree.exact_entries(a.teacher,set(ASSETS))
    from .kd_cache import verify_assets
    verify_assets(a.teacher)
    fa=get_json(a.out/'reduced-feasibility.json')
    if not fa['feasible'] or fa['selected_sha256']!=SELECT or fa['old_reduced_sha256']!=OLD or fa['selection_code_sha256']!=REDUCED_CODE or fa['design_sha256']!=DESIGN:raise ValueError('Feasibility audit mismatch')


def rowdata(rows):return [[r.id,r.text,r.label] for r in rows]
def rowdigest(rows):return digest(rowdata(rows))
def read_cohorts(a):
    p=a.out/'cohorts.json';m=get_json(a.out/'cohorts-lock.json')
    if sha256(p)!=m['sha256'] or m['broad_sha256']!=SELECT or m['old_sha256']!=OLD:raise ValueError('Cohort payload changed')
    v=get_json(p);out={k:[Row(*r) for r in v[k]] for k in ('old','broad')}
    if len(out['old'])!=1205 or len(out['broad'])!=1205 or rowdigest(out['old'])!=OLD or rowdigest(out['broad'])!=SELECT:raise ValueError('Cohort identity mismatch')
    return out


def prepare(a):
    ensure_fit_allowed(a.out);base_checks(a)
    if (a.out/'cohorts-lock.json').exists():
        read_cohorts(a);print('cohorts already bound; skip',flush=True);return
    if (a.out/'cohorts.json').exists():raise ValueError('Unbound cohort payload; preserve and inspect')
    rows,audit=reduced.prepare(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    if not audit['feasible'] or audit['selected_sha256']!=SELECT or audit['old_reduced_sha256']!=OLD:raise ValueError('Selection failed to reproduce')
    old,oa=prior.prepare(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    if oa['selected_sha256']!=train.SELECTION_HASH:raise ValueError('Old selection mismatch')
    old=old[:137]+old[138:]
    if rowdigest(old)!=OLD:raise ValueError('Old reduced selection mismatch')
    put_json(a.out/'cohorts.json',dict(old=rowdata(old),broad=rowdata(rows)))
    put_json(a.out/'cohorts-lock.json',dict(sha256=sha256(a.out/'cohorts.json'),old_sha256=OLD,broad_sha256=SELECT,rows=1205,
              old_control_removal=137,original_test_opened=False,model_predictions_used_for_selection=False))
    print('cohorts frozen and bound',flush=True)


def cache(a):
    ensure_fit_allowed(a.out);base_checks(a);rows=read_cohorts(a);meta=a.out/'teacher-broad.json';dest=a.out/'teacher-broad.safetensors'
    if meta.exists():
        info=get_json(meta)
        if not dest.is_file() or sha256(dest)!=info['sha256'] or info['selected_sha256']!=SELECT:raise ValueError('Changed teacher cache')
        print('teacher cache already bound; skip',flush=True);return
    if dest.exists():raise ValueError('Unbound teacher cache; preserve and inspect')
    t0=time.monotonic();model,tok=load_teacher(a.teacher);student,stok,_=load_bundle(a.base);del student
    seq=teacher_tokens(tok,rows['broad'],64);sseq=teacher_tokens(stok,rows['broad'],64)
    if seq!=sseq:raise ValueError('Teacher and student tokenizer IDs differ')
    z=predict(model,tok,seq,32);again=predict(model,tok,seq,32)
    if not torch.equal(z,again):raise ValueError('Teacher deterministic train-only passes differ')
    if z.shape!=(1205,2) or not torch.isfinite(z).all():raise ValueError('Invalid teacher logits')
    tmp=a.out/'teacher-broad.safetensors.pending';save_file({'logits':z.contiguous()},str(tmp));os.replace(tmp,dest)
    disagreements=int((z.argmax(1)!=torch.tensor([r.label for r in rows['broad']])).sum())
    put_json(meta,dict(sha256=sha256(dest),selected_sha256=SELECT,teacher_revision=REVISION,teacher_assets=ASSETS,
                       token_ids_sha256=digest(seq),shape=[1205,2],deterministic_passes=2,seconds=time.monotonic()-t0,
                       teacher_gold_disagreement_count=disagreements,original_test_opened=False))
    print('teacher train-only cache bound; seconds',round(time.monotonic()-t0,1),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','cache'])
    for n in ('data','base','tree-a','tree-b','out','prior','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    with writer(a.out):{'prepare':prepare,'cache':cache}[a.stage](a)
if __name__=='__main__':main()
