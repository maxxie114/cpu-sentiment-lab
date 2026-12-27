from types import SimpleNamespace
import pytest
import torch
from cpu_sentiment import starting_point_regularization as m


def test_starting_point_penalty_zero_and_gradient():
    model=torch.nn.Linear(2,1,bias=True);reference=m.parameter_reference(model)
    assert m.starting_point_penalty(model,reference).item()==0.0
    with torch.no_grad():model.weight.add_(2.)
    loss=m.starting_point_penalty(model,reference,alpha=.01)
    assert torch.allclose(loss,torch.tensor(.04))
    loss.backward()
    assert torch.allclose(model.weight.grad,torch.full_like(model.weight,.02))
    assert all(not q.requires_grad for q in reference.values())


def test_reference_rejects_missing_changed_and_nonfinite():
    model=torch.nn.Linear(2,1);ref=m.parameter_reference(model)
    with pytest.raises(ValueError):m.starting_point_penalty(model,{})
    invalid=dict(ref);invalid['weight']=torch.zeros(9)
    with pytest.raises(ValueError):m.starting_point_penalty(model,invalid)
    invalid=dict(ref);invalid['weight']=torch.full_like(ref['weight'],float('nan'))
    with pytest.raises(ValueError):m.starting_point_penalty(model,invalid)
    with pytest.raises(ValueError):m.starting_point_penalty(model,ref,alpha=-1.)


def test_dev_must_not_open_before_freeze(tmp_path):
    with pytest.raises(ValueError,match='Freeze required'):m.dev(SimpleNamespace(out=tmp_path))
    assert not (tmp_path/'dev-opened.json').exists()


def test_inventory_rejects_unbound_evidence_and_unknown_arm(tmp_path):
    (tmp_path/'dev').mkdir()
    with pytest.raises(ValueError,match='dev evidence'):m.inventory(tmp_path,'fit')
    (tmp_path/'dev').rmdir();(tmp_path/'arms'/'unknown').mkdir(parents=True)
    with pytest.raises(ValueError,match='Unknown arm'):m.inventory(tmp_path,'fit')


def test_zero_strength_has_zero_gradient():
    model=torch.nn.Linear(2,1);ref=m.parameter_reference(model)
    with torch.no_grad():model.weight.add_(1.)
    m.starting_point_penalty(model,ref,alpha=0.).backward()
    assert torch.count_nonzero(model.weight.grad)==0


def test_treatment_cache_metrics_are_recomputed():
    import numpy as np
    gold=np.array([0,1,1]);v={'n':3,'predictions':[0,0,1],'correct':2,'accuracy':2/3,'cross_entropy':.1}
    assert m.validate_prediction_metrics(v,gold)==2
    with pytest.raises(ValueError,match='metric'):m.validate_prediction_metrics(dict(v,accuracy=1.0),gold)
    with pytest.raises(ValueError,match='metric'):m.validate_prediction_metrics(dict(v,accuracy=float('nan')),gold)
    with pytest.raises(ValueError,match='metric'):m.validate_prediction_metrics(dict(v,cross_entropy=float('nan')),gold)
    with pytest.raises(ValueError,match='shape'):m.validate_prediction_metrics(dict(v,n=4),gold)


def test_inventory_allows_only_known_interruption_artifacts(tmp_path):
    d=tmp_path/'arms'/'old-461';(d/'checkpoints'/'step-0016.pending').mkdir(parents=True)
    (d/'checkpoints'/'step-0024.interrupted-123').mkdir();(d/'bundle.pending').mkdir()
    (d/'bundle.interrupted-456').mkdir();m.inventory(tmp_path,'fit')
    (d/'checkpoints'/'unknown.pending').mkdir()
    with pytest.raises(ValueError,match='checkpoint entry'):m.inventory(tmp_path,'fit')


def test_pending_checkpoint_preserved_and_resume_loadable(tmp_path):
    cp=tmp_path/'checkpoints';(cp/'step-0016.pending').mkdir(parents=True)
    (cp/'step-0016.pending'/'partial').write_text('preserve')
    state=dict(arm='old',seed=461,lock_sha256='lock',plan_sha256='plan',total_updates=24,next_batch=16,
      model={'w':torch.tensor([1.])},optimizer={},rng=torch.get_rng_state(),rng_trace=['x']*16,seconds=1.,sums=[0.]*4)
    m.write_checkpoint(cp,state)
    preserved=list(cp.glob('step-0016.interrupted-*'))
    assert len(preserved)==1 and (preserved[0]/'partial').read_text()=='preserve'
    loaded,h=m.h.load_latest_checkpoint(cp,'old',461,'lock','plan',24)
    assert loaded['next_batch']==16 and h==m.sha256(cp/'step-0016'/'state.pt')


def test_required_inputs_include_predecessor_metadata_and_no_test_paths(monkeypatch):
    monkeypatch.setattr(m,'predecessor_manifest',lambda: {'inputs':{n:'hash' for n in m.OLD_INPUTS},'sources':{}})
    names=m.required_inputs()
    for name in ('coverage-run/teacher-broad.json','coverage-run/reduced-feasibility.json',
                 'coverage-run/feasibility.json','coverage-run/amended-feasibility.json','phrase-run-v2/teacher.json'):
        assert name in names
    assert not any('.test' in n.lower() for n in names)


def test_all_controls_validated_before_any_new_prediction(tmp_path,monkeypatch):
    proto=tmp_path/'protocol.json';proto.write_text('{}');records=[]
    for name in m.NAMES:
        arm,seed=name.rsplit('-',1);records.append(dict(arm=arm,seed=int(seed)))
    m.put_json(tmp_path/'freeze.json',dict(protocol_sha256=m.sha256(proto),arms=records))
    rows=[SimpleNamespace(id='dev:1',text='x',label=0)]
    cfg={};plock={'batch_plan_sha256':{'461':'p','467':'q'}}
    value=(cfg,None,None,None,rows,None,None,None,None,None,None,{'arms':records},plock)
    monkeypatch.setattr(m,'inventory',lambda *a:None)
    monkeypatch.setattr(m,'verify_protocol',lambda a:value)
    monkeypatch.setattr(m.prior,'validate_done',lambda d,arm,seed,*args:next(x for x in records if x['arm']==arm and x['seed']==seed))
    monkeypatch.setattr(m.h,'row_digest',lambda rows:'digest')
    monkeypatch.setattr(m,'controls',lambda *a:(_ for _ in ()).throw(ValueError('bad control')))
    monkeypatch.setattr(m,'treatment_prediction',lambda *a:pytest.fail('new dev inference started'))
    with pytest.raises(ValueError,match='bad control'):m.dev(SimpleNamespace(out=tmp_path))
    assert not (tmp_path/'dev-opened.json').exists()


def test_pending_bundle_is_preserved_and_replaced(tmp_path,monkeypatch):
    d=tmp_path/'arm';d.mkdir();pending=d/'bundle.pending';pending.mkdir();(pending/'partial').write_text('preserve')
    def save(folder,model,base,metadata):
        folder.mkdir();m.put_json(folder/'model.json',metadata)
        (folder/'model.safetensors').write_bytes(b'weights');(folder/'vocab.txt').write_text('vocab')
    monkeypatch.setattr(m.h,'save',save)
    bundle=m.install_bundle(d,torch.nn.Linear(1,1),tmp_path,{'kind':'toy'},0,24)
    assert bundle.is_dir() and len(list(d.glob('bundle.interrupted-*')))==1
    assert (next(d.glob('bundle.interrupted-*'))/'partial').read_text()=='preserve'


def test_complete_pending_prediction_is_recovered_without_inference(tmp_path,monkeypatch):
    name='old-461';bundle=tmp_path/'arms'/name/'bundle';bundle.mkdir(parents=True);(bundle/'model.safetensors').write_bytes(b'weights')
    pending=tmp_path/'dev'/(name+'.pending');pending.mkdir(parents=True)
    value={'name':name,'predictions':[0,1],'n':2,'correct':2,'accuracy':1.,'cross_entropy':.1,
           'model_sha256':m.sha256(bundle/'model.safetensors'),'dev_rows_sha256':'rows'}
    m.put_json(pending/'prediction.json',value);(pending/'sha256.txt').write_text(m.sha256(pending/'prediction.json')+'\n')
    monkeypatch.setattr(m,'load_bundle',lambda *a:pytest.fail('valid pending cache should not rerun inference'))
    got=m.treatment_prediction(SimpleNamespace(out=tmp_path),{'arm':'old','seed':461},[([1],0),([2],1)],'rows')
    assert got==value and (tmp_path/'dev'/name).is_dir() and not pending.exists()


def test_protocol_rejects_unexpected_data_before_any_input_read(tmp_path,monkeypatch):
    def reject(*args):raise ValueError('unexpected data entry')
    monkeypatch.setattr(m.prior.tree,'validate_inputs',reject)
    monkeypatch.setattr(m,'get_json',lambda *args:pytest.fail('protocol read started before inventory validation'))
    a=SimpleNamespace(data=tmp_path,base=tmp_path,tree_a=tmp_path,tree_b=tmp_path,prior=tmp_path,out=tmp_path)
    with pytest.raises(ValueError,match='unexpected data entry'):m.verify_protocol(a)


def test_invalid_pending_prediction_is_preserved_before_recomputation(tmp_path,monkeypatch):
    name='old-461';bundle=tmp_path/'arms'/name/'bundle';bundle.mkdir(parents=True);(bundle/'model.safetensors').write_bytes(b'weights')
    pending=tmp_path/'dev'/(name+'.pending');pending.mkdir(parents=True)
    bad={'name':name,'predictions':[0,1],'n':2,'correct':2,'accuracy':float('nan'),'cross_entropy':.1,
         'model_sha256':m.sha256(bundle/'model.safetensors'),'dev_rows_sha256':'rows'}
    m.put_json(pending/'prediction.json',bad);(pending/'sha256.txt').write_text(m.sha256(pending/'prediction.json')+'\n')
    monkeypatch.setattr(m,'load_bundle',lambda p:(object(),None,None))
    monkeypatch.setattr(m.h,'predict',lambda model,samples:torch.tensor([[2.,-1.],[-1.,2.]]))
    got=m.treatment_prediction(SimpleNamespace(out=tmp_path),{'arm':'old','seed':461},[([1],0),([2],1)],'rows')
    interrupted=list((tmp_path/'dev').glob(name+'.interrupted-*'))
    assert len(interrupted)==1 and (interrupted[0]/'prediction.json').exists()
    assert got['accuracy']==1. and (tmp_path/'dev'/name).is_dir()


def test_prior_data_inventory_precedes_control_archives(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'OUT',tmp_path/'out');(tmp_path/'out').mkdir()
    study=m.Path(m.__file__).parents[2]
    a=SimpleNamespace(out=tmp_path/'out',data=tmp_path/'data',base=tmp_path/'candidate',tree_a=tmp_path/'tree-data/tree-a.txt',
      tree_b=tmp_path/'tree-data/tree-b.txt',prior=study/'configs/repr-prespecified.json',
      config=study/'configs/research-phrase-target-v1.json',teacher=tmp_path/'teacher')
    monkeypatch.setattr(m.prior.tree,'validate_inputs',lambda *args:(_ for _ in ()).throw(ValueError('unexpected data entry')))
    monkeypatch.setattr(m,'sha256',lambda *args:pytest.fail('predecessor archive read began before data inventory'))
    with pytest.raises(ValueError,match='unexpected data entry'):m.verify_prior(a)


@pytest.mark.parametrize('name',['protocol.json','done.json','freeze.json','dev-opened.json','report.json'])
def test_interrupted_json_attempt_is_preserved_before_retry(tmp_path,name):
    target=tmp_path/name;pending=target.with_suffix(target.suffix+'.tmp');pending.write_text('partial evidence')
    m.safe_put_json(target,{'ok':True})
    backups=list(tmp_path.glob(name+'.interrupted-*'))
    assert len(backups)==1 and backups[0].read_text()=='partial evidence'
    assert m.get_json(target)=={'ok':True}
    with pytest.raises(ValueError,match='already exists'):m.safe_put_json(target,{'ok':False})


def test_interrupted_freeze_blocks_fitting_but_allows_freeze_retry(tmp_path):
    (tmp_path/'freeze.json.tmp').write_text('partial')
    m.inventory(tmp_path,'freeze')
    with pytest.raises(ValueError,match='Freeze was attempted'):m.inventory(tmp_path,'fit')


def test_interrupted_done_records_are_allowed_for_recovery(tmp_path):
    d=tmp_path/'arms'/'old-461';d.mkdir(parents=True)
    (d/'done.json.tmp').write_text('partial');(d/'done.json.interrupted-123').write_text('old')
    m.inventory(tmp_path,'fit')


def test_predecessor_manifest_rejects_test_or_traversal_paths(monkeypatch):
    good={n:'x' for n in m.OLD_INPUTS}
    monkeypatch.setattr(m,'safe_path',lambda root,name:m.Path(root)/name)
    with pytest.raises(ValueError,match='exact allowlist'):
        m.validate_predecessor_manifest({'inputs':dict(good,**{'data/sst/stsa.binary.test':'x'}),'sources':{}})
    with pytest.raises(ValueError,match='exact allowlist'):
        m.validate_predecessor_manifest({'inputs':dict(good,**{'../other':'x'}),'sources':{}})
    with pytest.raises(ValueError,match='Forbidden predecessor source'):
        m.validate_predecessor_manifest({'inputs':good,'sources':{'/absolute':'x'}})
    m.validate_predecessor_manifest({'inputs':good,'sources':{}})


def test_safe_path_rejects_aliases_and_symlinked_ancestors(tmp_path):
    (tmp_path/'safe').mkdir();(tmp_path/'safe'/'file').write_text('x')
    assert m.safe_path(tmp_path,'safe/file')==tmp_path/'safe'/'file'
    (tmp_path/'link').symlink_to(tmp_path/'safe',target_is_directory=True)
    for n in ('./safe/file','safe/../safe/file','link/file','/absolute','safe//file'):
        with pytest.raises(ValueError):m.safe_path(tmp_path,n)


def test_predecessor_precommit_hash_checked_before_manifest_use(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'OLD',tmp_path);(tmp_path/'precommit.json').write_text('{"inputs":{},"sources":{}}')
    with pytest.raises(ValueError,match='identity changed'):m.predecessor_manifest()


def test_interrupted_unbound_report_is_rejected(tmp_path):
    (tmp_path/'report.json.tmp').write_text('partial')
    with pytest.raises(ValueError,match='Unbound report'):m.inventory(tmp_path,'dev')
    (tmp_path/'dev-opened.json').write_text('{}');m.inventory(tmp_path,'dev')


def test_duplicate_freeze_records_rejected_before_any_prediction(tmp_path,monkeypatch):
    proto=tmp_path/'protocol.json';proto.write_text('{}');records=[]
    for name in m.NAMES:
        arm,seed=name.rsplit('-',1);records.append(dict(arm=arm,seed=int(seed)))
    m.put_json(tmp_path/'freeze.json',dict(protocol_sha256=m.sha256(proto),arms=records+[records[0]]))
    value=({},None,None,None,[],None,None,None,None,None,None,{'arms':records},{'batch_plan_sha256':{'461':'p','467':'q'}})
    monkeypatch.setattr(m,'inventory',lambda *a:None);monkeypatch.setattr(m,'verify_protocol',lambda a:value)
    monkeypatch.setattr(m.prior,'validate_done',lambda *a:pytest.fail('duplicate freeze passed inventory'))
    with pytest.raises(ValueError,match='Freeze mismatch'):m.dev(SimpleNamespace(out=tmp_path))
    assert not (tmp_path/'dev-opened.json').exists()


def test_interruption_backup_collision_never_clobbers_file(tmp_path,monkeypatch):
    monkeypatch.setattr(m.time,'time_ns',lambda:42)
    target=tmp_path/'report.json';pending=tmp_path/'report.json.tmp';pending.write_text('partial')
    old=tmp_path/'report.json.interrupted-420000';old.write_text('older evidence')
    m.safe_put_json(target,{'ok':True})
    assert old.read_text()=='older evidence'
    assert (tmp_path/'report.json.interrupted-420001').read_text()=='partial'
    assert m.get_json(target)=={'ok':True}


def test_interruption_backup_collision_never_clobbers_directory(tmp_path,monkeypatch):
    monkeypatch.setattr(m.time,'time_ns',lambda:42)
    pending=tmp_path/'bundle.pending';pending.mkdir();(pending/'evidence').write_text('partial')
    old=tmp_path/'bundle.interrupted-420000';old.mkdir();(old/'prior').write_text('older')
    backed=m.preserve_interrupted(pending,tmp_path/'bundle')
    assert (old/'prior').read_text()=='older' and (backed/'evidence').read_text()=='partial'
    assert backed.name=='bundle.interrupted-420001'


def test_output_guard_never_creates_wrong_output(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'OUT',tmp_path/'allowed')
    wrong=tmp_path/'wrong'
    with pytest.raises(ValueError,match='Unexpected output path'):m.output_guard(SimpleNamespace(out=wrong))
    assert not wrong.exists()
    (tmp_path/'allowed').mkdir();(tmp_path/'allowed'/'.writer.lock').symlink_to(tmp_path/'target')
    with pytest.raises(ValueError,match='Unsafe writer lock'):m.output_guard(SimpleNamespace(out=tmp_path/'allowed'))
    assert not (tmp_path/'target').exists()


def test_prior_freeze_rejects_duplicate_records():
    arms=[{'arm':n.rsplit('-',1)[0],'seed':int(n.rsplit('-',1)[1])} for n in m.NAMES]
    m.check_control_inventory({'lock_sha256':m.OLD_LOCK,'arms':arms})
    with pytest.raises(ValueError,match='Control inventory'):
        m.check_control_inventory({'lock_sha256':m.OLD_LOCK,'arms':arms+[arms[0]]})


def test_control_symlink_rejected_before_archive_hashing(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'OUT',tmp_path/'out');(tmp_path/'out').mkdir()
    study=m.Path(m.__file__).parents[2];target=tmp_path/'sealed';target.write_text('not accessed')
    control=tmp_path/'matched-run/dev/old-461';control.mkdir(parents=True);(control/'prediction.json').symlink_to(target)
    a=SimpleNamespace(out=tmp_path/'out',data=tmp_path/'data',base=tmp_path/'candidate',tree_a=tmp_path/'tree-data/tree-a.txt',
      tree_b=tmp_path/'tree-data/tree-b.txt',prior=study/'configs/repr-prespecified.json',
      config=study/'configs/research-phrase-target-v1.json',teacher=tmp_path/'teacher')
    monkeypatch.setattr(m.prior.tree,'validate_inputs',lambda *args:None)
    monkeypatch.setattr(m,'predecessor_manifest',lambda: {'inputs':{},'sources':{}})
    monkeypatch.setattr(m,'required_inputs',lambda:['matched-run/dev/old-461/prediction.json'])
    monkeypatch.setattr(m,'sha256',lambda *args:pytest.fail('hashing began before symlink rejection'))
    with pytest.raises(ValueError,match='Symlinked path'):m.verify_prior(a)
