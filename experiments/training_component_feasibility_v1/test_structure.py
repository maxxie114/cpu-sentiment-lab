"""Mutation checks for the portable, aggregate-only audit."""
import unittest
import verify_structure as v

class Public(unittest.TestCase):
    def setUp(self):
        self.x=v.load(v.ROOT/'aggregate.json',v.EVIDENCE);self.a=self.x['graph'];self.p=self.x['profiles'];self.s=self.x['proposed'];self.first=self.x['history']['1']
    def reject(self,why):
        with self.assertRaisesRegex(ValueError,why):v.check_records(self.x)
    def test_complete(self):
        d,t=v.run();self.assertTrue(d['proposed']['structurally_feasible']);self.assertEqual(sum(t['classification'].values()),4872)
    def test_partial_external(self):
        with self.assertRaisesRegex(ValueError,'together'):v.run(membership=v.ROOT/'unneeded.json')
    def test_source(self):
        self.x['component_source']='other';self.reject('locks')
    def test_vertex(self):
        self.a['rows']-=1;self.reject('full inventory')
    def test_edge(self):
        self.a['bag_star_edges']+=1;self.reject('graph inventory')
    def test_missing_fold(self):
        del self.x['history']['3'];self.reject('pilot')
    def test_inclusion(self):
        self.first['purged_nonroots']-=1;self.reject('historical membership')
    def test_category(self):
        self.first['classification']['direct']+=1;self.reject('query classification')
    def test_same_total(self):
        self.first['classification']['direct']+=1;self.first['classification']['removed_bridge']-=1;self.reject('distances')
    def test_retained_phrase(self):
        self.first['direct_edge_counts']['query_contains_nonroot']=1;self.first['direct_edge_counts']['query_contains_root']-=1;self.reject('direct edges')
    def test_shared_removed(self):
        self.first['removed_two_edges']-=1;self.reject('removed witness')
    def test_fit_subset(self):
        self.first['strict_fit_roots']+=1;self.reject('component exclusion')
    def test_inconsistent_graph(self):
        self.first['induced']['rows']+=1;self.reject('induced')
    def test_unordered_pairs(self):
        self.p['all']['between_pairs']-=1;self.reject('root pairs')
    def test_component_size(self):
        self.p['replication']['max_roots']-=1;self.reject('component count')
    def test_double_count(self):
        self.p['all']['root_sharing']['both']+=1;self.reject('profile size')
    def test_inconsistent_crossing(self):
        self.s['crossing_components']=1;self.reject('feasibility')
    def test_edge_crossing(self):
        self.s['crossing_edges']=1;self.reject('feasibility')
    def test_empty_commitment(self):
        self.s['assignment']='';self.reject('block IDs')
    def test_double_use(self):
        self.s['blocks']['1']['fit_hash']=self.s['blocks']['2']['fit_hash'];self.reject('unique blocks')
    def test_proposed_fit(self):
        self.s['blocks']['2']['fit']-=1;self.reject('block margins')
    def test_rootless(self):
        self.s['blocks']['0']['rootless_withheld']-=1;self.reject('partition totals')
    def test_near_boundary(self):
        # Keep all totals consistent but break the locked root-balance requirement.
        for code,offset in [('0',70),('1',-70)]:
            t=self.s['blocks'][code];t['queries']+=offset;t['fit_roots']-=offset
        self.reject('feasibility');self.s['structurally_feasible']=False;v.check_records(self.x)
    def test_exclusion_bound(self):
        s=v.totals(self.x);self.assertEqual(s['additional_exclusions'],s['fit']-s['strict_fit']);self.assertEqual(s['max_direct_decision_count'],16)
