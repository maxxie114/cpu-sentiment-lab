"""Standard-library graph logic and intervention tests on tiny invented graphs."""
import unittest
import graph_tools as g

class Logic(unittest.TestCase):
    def toy(self):
        # Q=0..4; F=5,6,9; removed=7,8. Direct 0, retained query path 1,
        # blocked-only 2 and 3, isolated 4. Edges use shorter -> longer orientation.
        a={(0,5),(1,0),(7,2),(7,6),(8,3),(8,7),(0,9)};adj=g.adjacent(10,a);p=g.partitions(adj,range(10))
        return g.classify(7,p,a,set(),adj,set(range(5)),{7,8},{5,6,9})
    def test_categories(self):self.assertEqual(self.toy()['classification'],dict(direct=1,via_queries=1,removed_bridge=2,separate=1))
    def test_witness(self):self.assertEqual(self.toy()['removed_two_edges'],1)
    def test_directions(self):
        z=self.toy();self.assertEqual(z['direct_edges'],2);self.assertEqual(z['distinct_fit_neighbors'],2);self.assertEqual(z['direct_edge_counts']['nonroot_contains_query'],1)
    def test_known_cost(self):
        z=self.toy();self.assertEqual((z['extra_drop_roots'],z['extra_drop_nonroots'],z['strict_fit']),(2,1,0))
    def test_incomplete_removal(self):
        a={(2,0)};adj=g.adjacent(3,a)
        with self.assertRaisesRegex(ValueError,'purge violation'):g.classify(2,[[0,2],[1]],a,set(),adj,{0},set(),{1,2})
    def test_unseen_branch(self):
        z=g.classify(2,[[0,2],[1]],{(2,0)},set(),g.adjacent(3,{(2,0)}),{0},{2},{1});self.assertEqual(z['classification']['separate'],1)
    def test_direct_bag(self):
        b={(0,2)};z=g.classify(2,[[0,2],[1]],set(),b,g.adjacent(3,b),{0},set(),{1,2});self.assertEqual(z['direct_edge_counts']['equal_bag_nonroot'],1)
    def test_banned(self):
        with self.assertRaisesRegex(ValueError,'banned'):g.distances([set()],{0},{0})
    def test_roster_failure(self):
        with self.assertRaisesRegex(ValueError,'roster'):g.classify(2,[[0],[1]],set(),set(),[set(),set()],{0},set(),{0,1})
    def test_full_profile(self):
        p=g.profile([[0,1,2],[3],[4,5],[6,7]],6,[0,0,1,2,2,3],range(5));self.assertEqual((p['within_pairs'],p['between_pairs'],p['rootless_rows']),(1,3,2));self.assertEqual(p['root_sharing'],dict(alone=1,same_only=0,other_only=3,both=2))
    def test_subset_profile(self):
        p=g.profile([[0,1,2],[3],[4,5],[6,7]],6,[0,0,1,2,2,3],range(1,5));self.assertEqual((p['within_pairs'],p['between_pairs'],p['roots']),(0,1,4))
    def test_feasible(self):
        parts=[[i,i+5] for i in range(5)]+[[i] for i in range(10,15)];a=g.assign(parts,5,15);self.assertTrue(g.split_summary(a,parts,5,{(i,i+5) for i in range(5)},set())['structurally_feasible'])
    def test_crossing(self):
        p=[[i,i+5] for i in range(5)];a=g.assign(p,5,10);a[5],a[6]=a[6],a[5];z=g.split_summary(a,p,5,{(0,5),(1,6)},set());self.assertFalse(z['structurally_feasible']);self.assertEqual(z['crossing_components'],2);self.assertEqual(z['crossing_edges'],2)
    def test_missing_vertex(self):
        with self.assertRaisesRegex(ValueError,'inventory'):g.assign([[0,1],[2,3],[3,4]],5,6)
    def test_singleton_blocks(self):
        blocks=[[k] for k in range(25)];z=g.assign(blocks,10,25);self.assertEqual([z.count(i) for i in range(5)],[5]*5)
    def test_roots_first(self):
        b=[[i] for i in range(5)]+[[5,6,7,8,9]];a=g.assign(b,5,10);self.assertEqual(set(a[:5]),set(range(5)));self.assertEqual(len(set(a[5:])),1)
