"""Synthetic contracts and bundled-checkpoint probes; no accuracy/timing claim."""
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import ExitStack
import copy
import json
import tempfile
import unittest
import numpy as np
import torch

from fixtures import groups, identical, oracle
from cadg_phase1.optimizations import group_stats, track_votes, component_index
from cadg_phase1.optimizations.handoff import FrameInputs

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


class Contracts(unittest.TestCase):
    def test_feature_reductions_bitwise(self):
        base=oracle()
        adapter=NS(_feature_oracle=base,_build_features=base._build_features)
        rows=groups(120)
        for row,result in zip(rows,group_stats.build_group_features(adapter,rows,7)):
            identical(base._build_features(row),result)

    def test_component_queries_keep_order(self):
        labels=np.array([[3,0,2],[2,3,2],[0,2,1]],np.int32)[:,::-1]
        seed=NS(row=0,column=0)
        points,seeds=component_index.build_lookup(labels,[seed])
        for label in np.unique(labels[labels>0]):
            np.testing.assert_array_equal(points[int(label)],np.argwhere(labels==label))
        self.assertIs(seeds[int(labels[0,0])][0],seed)

    def test_shared_inputs_reject_cross_frame(self):
        token=object();a=object();pack=FrameInputs.empty(a,token)
        with self.assertRaises(ValueError):pack.select(a,object(),[],[])
        edge,valid,baseline=pack.select(a,token,[],[])
        self.assertEqual(edge.shape,(0,5,24))

    def test_vote_index_preserves_votes(self):
        from cadg_phase1.podp import PODPBuilder,PODPConfig
        from cadg_phase1.types import CameraIntrinsics
        rng=np.random.default_rng(71)
        for radius in (0,1,12):
            base=PODPBuilder(CameraIntrinsics(),PODPConfig(probability_radius=radius))
            locations=rng.choice(60*80,300,replace=False)
            base.latest.update(pixel_x=(locations%80).astype(np.uint16),
                pixel_y=(locations//80).astype(np.uint16),primitive_id=rng.integers(1,5,300,dtype=np.uint32))
            base.latest_primitives=[NS(primitive_id=i,track_votes={},association_confidence=.5) for i in range(1,5)]
            obs=[NS(pixel=tuple(p),track_id=i%7,association_probability=.8,refinement_confidence=.9)
                 for i,p in enumerate(rng.uniform((-5,-5),(85,65),(100,2)))]
            optimized=copy.deepcopy(base)
            base._attach_track_votes(obs)
            with track_votes.applied(optimized):optimized._attach_track_votes(obs)
            for a,b in zip(base.latest_primitives,optimized.latest_primitives):
                self.assertEqual(list(a.track_votes.items()),list(b.track_votes.items()))
                self.assertEqual(np.float64(a.association_confidence).tobytes(),np.float64(b.association_confidence).tobytes())
            self.assertNotIn('_attach_track_votes',optimized.__dict__)

    def test_pretrained_model_and_accepted_context(self):
        from run_frontend import prepare_config
        from cadg_phase1.pipeline import CadgPythonPipeline
        from cadg_phase1.optimizations import accepted_frontend
        from cadg_phase1.gat_dynamic_v2.temporal_features import TemporalObservation
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);conf=prepare_config(ROOT/'configs/tabletop.json','cpu')
            (d/'config.json').write_text(json.dumps(conf),encoding='utf-8')
            pipeline=CadgPythonPipeline(d/'config.json',d/'output')
            sample=[row for row in groups(12,invalid=False) if row]
            candidates=[candidate for row in sample for candidate in row]
            expected=pipeline.gat.compute(candidates)
            old=pipeline.podp.seeded_grower
            with accepted_frontend(pipeline):
                actual,legacy,pack=pipeline.gat.compute_shared(candidates,frame_token=object())
                identical(expected[0],actual);identical(expected[1],legacy)
                self.assertEqual(pack.edge.shape[0],len(sample))
            self.assertIs(pipeline.podp.seeded_grower,old)
            self.assertNotIn('compute_shared',pipeline.gat.__dict__)
            self.assertEqual(pipeline.dynamic_head_v3.model.parameter_report()['total'],107274)


if __name__=='__main__':unittest.main()
