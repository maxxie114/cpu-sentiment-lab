from argparse import Namespace
from zipfile import ZipFile

import pytest

import study as s
from test_engine import toy


def test_no_fit_when_original_protocol_or_public_record_is_missing(tmp_path):
    a=Namespace(stage='fit',out=tmp_path/'run',cache=tmp_path/'cache')
    with pytest.raises(ValueError,match='original protocol'):s.execute(a)
    a.out.mkdir();(a.out/'protocol.json').write_text('{}');a.archive=a.protocol_sha=a.archive_sha=None
    with pytest.raises(ValueError,match='independent download'):s.execute(a)
    assert not (a.out/'arms').exists()


def test_archive_pins_and_bytes(tmp_path):
    p=tmp_path/'protocol.json';z=tmp_path/'review.zip';name='engine.py'
    expected={'source':{name:s.sha256(s.HERE/name)}};s.bind(p,expected)
    def emit(data):
        with ZipFile(z,'w') as w:
            w.writestr('protocol.json',p.read_bytes());w.writestr('study/'+name,data)
    emit((s.HERE/name).read_bytes());h=s.sha256(z);s.verify_public(p,expected,z,h,s.sha256(p))
    emit(b'incorrect')
    with pytest.raises(ValueError,match='archive pin'):s.verify_public(p,expected,z,h,s.sha256(p))
    with pytest.raises(ValueError,match='source mismatch'):s.verify_public(p,expected,z,s.sha256(z),s.sha256(p))
    with pytest.raises(ValueError,match='protocol pin'):s.verify_public(p,expected,z,s.sha256(z),'wrong')


@pytest.mark.parametrize('extra',['dev-opened.json','report.json','other','freeze.json.tmp'])
def test_stage_markers_fail_closed(tmp_path,extra):
    (tmp_path/extra).touch()
    with pytest.raises(ValueError):s.verify_layout(tmp_path)


def test_budget_preserves_unfinished_reservation(tmp_path):
    c=tmp_path/'clock';c.mkdir();s.bind(c/'00000.open',dict(prior=0.,reserve=180.,binding='test'))
    assert s.accounted(c,'test')==(180.,1)
    with s.reserve(tmp_path,'test'):pass
    spent,n=s.accounted(c,'test');assert 180<=spent<181 and n==2
    with pytest.raises(ValueError):s.accounted(c,'other')
    (c/'00000.open').unlink()
    with pytest.raises(ValueError,match='missing'):s.accounted(c,'test')


def test_cap_blocks_next_action(tmp_path):
    c=tmp_path/'clock';c.mkdir();s.bind(c/'00000.open',dict(prior=0.,reserve=s.ARM_CAP,binding='test'))
    with pytest.raises(ValueError,match='exhausted'):
        with s.reserve(tmp_path,'test'):pytest.fail('unexpected work')


def test_committed_segments_then_atomic_endpoint(tmp_path):
    cfg,data,l,plan=toy();m=s.en.Engine(cfg,l,503,'replay')
    assert s.fit_segments(tmp_path,'A',m,data,plan,1)==2
    assert not (tmp_path/'endpoint.safetensors').exists()
    with pytest.raises(ValueError,match='incomplete'):s.check_done(tmp_path,'A',m.start,l)
    m2=s.en.Engine(cfg,l,503,'replay');assert s.fit_segments(tmp_path,'A',m2,data,plan,4)==8
    rec,ref=s.check_done(tmp_path,'A',m.start,l)
    assert rec['steps']==8 and sorted(ref)==l.boundaries
    with pytest.raises(ValueError,match='completed'):s.fit_segments(tmp_path,'A',m2,data,plan,4)
    dest=tmp_path/'endpoint.safetensors';dest.write_bytes(b'broken')
    with pytest.raises(ValueError,match='done binding'):s.check_done(tmp_path,'A',m.start,l)


def test_mismatched_paired_trace_cannot_commit(tmp_path):
    cfg,d,l,p=toy();m=s.en.Engine(cfg,l,503,'edit')
    with pytest.raises(ValueError,match='trace mismatch'):s.fit_segments(tmp_path,'A',m,d,p,1,{2:'wrong'})
    assert not (tmp_path/'step-0002').exists()


def test_complete_inventory_and_balance():
    assert len(set(s.NAMES))==9
    for j in range(3):assert set(a for _,a in s.ORDER[j::3])==set(s.ARMS)
    pins={str(i):str(i) for i in s.SEEDS}
    rows={k:dict(initial=k[:3],trace=k[:3],rng=k[:3]) for k in s.NAMES}
    s.validate_pairs(rows,pins)
    rows['509-replay']['rng']='wrong'
    with pytest.raises(ValueError,match='rng'):s.validate_pairs(rows,pins)
    rows.pop('509-replay')
    with pytest.raises(ValueError,match='inventory'):s.validate_pairs(rows,pins)


def test_entire_control_flow_tiny_random_inputs_only(tmp_path,monkeypatch):
    """Exercise the public-pin gate, all 9 toy endpoints and immutable freeze."""
    cfg,data,layout,batches=toy()
    monkeypatch.setattr(s,'LAYOUT',layout)
    expected=dict(initial={str(seed):s.en.Engine(cfg,layout,seed,'edit').start for seed in s.SEEDS},
                  source={'engine.py':s.sha256(s.HERE/'engine.py')},
                  plans={str(seed):s.digest(batches) for seed in s.SEEDS},per_pass={str(seed):{} for seed in s.SEEDS})
    monkeypatch.setattr(s,'audit_cache',lambda *a:(data,cfg))
    monkeypatch.setattr(s,'protocol',lambda *a:expected)
    monkeypatch.setattr(s.en,'plan',lambda *a:batches)
    a=Namespace(stage='protocol',out=tmp_path/'run',cache=tmp_path/'cache',manifest_sha='toy',config='toy')
    s.execute(a);p=a.out/'protocol.json';a.archive=tmp_path/'download.zip'
    with ZipFile(a.archive,'w') as z:
        z.writestr('protocol.json',p.read_bytes());z.writestr('study/engine.py',(s.HERE/'engine.py').read_bytes())
    a.archive_sha=s.sha256(a.archive);a.protocol_sha=s.sha256(p);a.stage='fit';a.arm=s.NAMES[1];a.segments=4
    with pytest.raises(ValueError,match='out-of-order'):s.execute(a)
    for i,name in enumerate(s.NAMES):
        a.stage='fit';a.arm=name
        if i==0:
            a.segments=2;s.execute(a);a.segments=4
        s.execute(a)
        if i==7:
            a.stage='freeze'
            with pytest.raises(ValueError,match='missing arm'):s.execute(a)
            assert not (a.out/'freeze.json').exists()
    a.stage='freeze';s.execute(a)
    assert len(s.read(a.out/'freeze.json')['arms'])==9
    a.stage='fit'
    with pytest.raises(ValueError,match='frozen'):s.execute(a)
