"""Synthetic equivalence including ties, holes, cache lifetime and full PODP."""
from __future__ import annotations
import argparse
import copy
import dataclasses
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from cadg_phase1.optimizations.seed_exact import optimized_class, install


def equal(a, b):
    if isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.tobytes() == b.tobytes(), "Array bytes differ"
    elif dataclasses.is_dataclass(a):
        for field in dataclasses.fields(a):
            equal(getattr(a, field.name), getattr(b, field.name))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b, (a, b)


class Contracts(unittest.TestCase):
    def setUp(self):
        from cadg_phase1.seeded_growth import SeededSurfaceGrower
        from cadg_phase1.podp import PODPConfig
        from cadg_phase1.types import CameraIntrinsics
        self.camera = CameraIntrinsics()
        self.config = PODPConfig(minimum_points=2)
        self.old = SeededSurfaceGrower(self.camera, self.config)
        self.new = optimized_class(SeededSurfaceGrower)(self.camera, self.config)

    def test_graph_random_and_equal_distance_ties(self):
        from cadg_phase1.seeded_growth import SurfaceSeed
        rng = np.random.default_rng(21)
        for case in range(100):
            h, w = rng.integers(1, 15, size=2)
            valid = rng.random((h, w)) > .2
            horizontal = (rng.random((h, max(0,w-1))) > .3) & valid[:, :-1] & valid[:, 1:]
            vertical = (rng.random((max(0,h-1), w)) > .3) & valid[:-1] & valid[1:]
            hc = rng.choice([0., .001, .005, .005+5e-13, np.inf], horizontal.shape)
            vc = rng.choice([0., .001, .005, .005+5e-13, np.inf], vertical.shape)
            if case % 2:
                hc = rng.random(horizontal.shape)*.01
                vc = rng.random(vertical.shape)*.01
            points = np.argwhere(valid)
            seeds = [SurfaceSeed(int(r), int(c), "bootstrap") for r,c in points[::max(1,len(points)//5)]]
            if case % 3 == 0 and seeds:
                seeds.append(seeds[0])
            self.config.maximum_geodesic_radius_m = [0., .005, .03, 1.][case%4]
            args = (seeds, valid, horizontal, vertical, hc, vc)
            equal(self.old._grow(*args), self.new._grow(*args))

    def test_empty_graph(self):
        for h,w in [(0,0),(1,1),(0,3),(3,0)]:
            valid = np.zeros((h,w), bool)
            hmask, vmask = np.zeros((h,max(0,w-1)),bool), np.zeros((max(0,h-1),w),bool)
            args = ([],valid,hmask,vmask,hmask.astype(float),vmask.astype(float))
            equal(self.old._grow(*args), self.new._grow(*args))

    def test_snap_boundary_ties_and_nonfinite(self):
        rng = np.random.default_rng(31)
        yy,xx = np.mgrid[0:480:3,0:640:3]
        valid,depth = rng.random(xx.shape)>.8, rng.random(xx.shape)+.5
        self.new._selection_cache = {"axes":(xx,yy,xx[0].astype(float),yy[:,0].astype(float))}
        xy = [(0.,0.),(639.,479.),(-9.,0.),(9.,0.),(1.5,1.5),(np.nan,2.),(np.inf,2.)]
        xy += list(rng.uniform([-30,-30],[670,510],size=(600,2)))
        for radius in [1.,9.,9.000000000000002]:
            self.config.seed_snap_radius_pixels = radius
            for i,(x,y) in enumerate(xy):
                d = [0.,.7,np.nan,np.inf][i%4]
                self.assertEqual(self.old._snap(x,y,d,xx,yy,depth,valid),
                                 self.new._snap(x,y,d,xx,yy,depth,valid))

    def test_irregular_snap_fallback(self):
        xx = np.array([[4,0],[2,6]])
        yy = np.array([[1,1],[3,3]])
        args = (2.,2.,.6,xx,yy,np.full((2,2),.6),np.ones((2,2),bool))
        self.assertEqual(self.old._snap(*args), self.new._snap(*args))

    def test_full_partition_with_priors_and_missing_regions(self):
        from cadg_phase1.types import RgbdFrame, Observation
        rng = np.random.default_rng(32)
        yy,xx = np.mgrid[0:90:3,0:120:3]
        depth = np.full(xx.shape,.6)
        world = np.stack([xx*.001,yy*.001,depth],axis=-1)
        rgb = np.full(world.shape,100,np.uint8)
        probability = np.full(xx.shape,.2,np.float32)
        valid = np.ones(xx.shape,bool)
        valid[3:10,15:17] = False
        rgb[:,20:] = 180
        observations = [Observation(i,i,(float(x),float(y)),np.array([0.,0.,.6]),.6,
                                    association_probability=.95,refinement_confidence=.8)
                        for i,(x,y) in enumerate(rng.uniform([0,0],[119,89],size=(100,2)))]
        self.config.maximum_geodesic_radius_m = .009
        self.config.maximum_seeds_per_component = 3
        self.config.bootstrap_seed_spacing_pixels = 60
        for fid in range(3):
            pose = np.eye(4); pose[0,3] = fid*.002
            frame = RgbdFrame(fid,fid/15,np.empty((90,120,3),np.uint8),depth,pose)
            tracks = [SimpleNamespace(centroid=np.array([0.,0.,.6]),primitive_id=7)]
            args = (frame,observations,tracks,{},xx,yy,depth,world,rgb,probability,valid)
            equal(self.old.partition(*args), self.new.partition(*args))
            self.assertIsNone(self.new._growth_cache)
            self.assertFalse(hasattr(self.new,"_selection_cache"))

    def test_podp_temporal_integration(self):
        from cadg_phase1.podp import PODPBuilder, PODPConfig
        from cadg_phase1.types import CameraIntrinsics, RgbdFrame, Observation
        camera = CameraIntrinsics(fx=200,fy=200,cx=59.5,cy=44.5,depth_scale=1000)
        config = PODPConfig(segmentation_mode="seeded_surface",minimum_points=3,
            workspace_min_x=-1,workspace_max_x=1,workspace_min_y=-1,workspace_max_y=1,
            workspace_min_z=.1,workspace_max_z=1,maximum_geodesic_radius_m=.03)
        old,new = PODPBuilder(camera,config),PODPBuilder(camera,copy.deepcopy(config))
        install(new)
        for fid in range(6):
            depth = np.full((90,120),600,np.uint16); depth[20:30,50:60] = 0
            rgb = np.full((90,120,3),120,np.uint8); rgb[:,60:] = 190
            pose = np.eye(4); pose[1,3] = fid*.002
            frame = RgbdFrame(fid,fid/15,rgb,depth,pose)
            observations = [Observation(1,1,(30.+fid,45.),np.array([0.,0.,.6]),.6,
                association_probability=.99,refinement_confidence=.8)] if fid != 3 else []
            old.integrate(frame,observations); new.integrate(frame,observations)
            for key in ("latest","latest_primitives","latest_seeds","tracks","history",
                        "track_to_primitive","next_primitive_id","latest_seed_kind_counts"):
                equal(getattr(old,key),getattr(new,key))


def benchmark():
    from cadg_phase1.types import CameraIntrinsics, RgbdFrame, Observation
    from cadg_phase1.podp import PODPBuilder, PODPConfig
    camera = CameraIntrinsics(depth_scale=1000)
    config = PODPConfig(segmentation_mode="seeded_surface",minimum_points=15,
        workspace_min_x=-1,workspace_max_x=1,workspace_min_y=-1,workspace_max_y=1,
        workspace_min_z=.1,workspace_max_z=1)
    old,new = PODPBuilder(camera,config),PODPBuilder(camera,copy.deepcopy(config))
    install(new)
    rgb = np.full((480,640,3),120,np.uint8)
    depth = np.zeros((480,640),np.uint16); depth[100:250,100:280] = 600
    depth[260:350,350:470] = 650
    frame = RgbdFrame(0,0.,rgb,depth,np.eye(4))
    rng = np.random.default_rng(777)
    obs = [Observation(i,i,(float(x),float(y)),np.zeros(3),.6,
                      association_probability=.95,refinement_confidence=.8)
           for i,(x,y) in enumerate(rng.uniform([0,0],[639,479],(800,2)))]
    probability, confidence = old._probability_maps(depth.shape, obs)
    xx,yy,d,w,c,p,_,v = old._sample(frame,probability,confidence)
    args = (frame,obs,[],{},xx,yy,d,w,c,p,v)
    equal(old.seeded_grower.partition(*args),new.seeded_grower.partition(*args))
    times = {"baseline":[],"optimized":[]}
    for repeat in range(6):
        order = [("baseline",old),("optimized",new)]
        if repeat%2: order.reverse()
        for name,builder in order:
            start = time.perf_counter(); builder.seeded_grower.partition(*args)
            times[name].append(time.perf_counter()-start)
    return {"scope":"synthetic_cpu_partition_only_not_scene004_or_full_pipeline",
            "bitwise_equal":True,"seconds":times,
            "median_speedup":float(np.median(times["baseline"])/np.median(times["optimized"]))}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--runtime",type=Path,required=True)
    parser.add_argument("--benchmark",action="store_true")
    args = parser.parse_args(); sys.path.insert(0,str(args.runtime.resolve()))
    import cv2; cv2.setNumThreads(1)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    if not result.wasSuccessful(): return 1
    print(json.dumps({"status":"PASS","tests":result.testsRun,"real_sequences_opened":False,
                      "step2_implemented":False},indent=2))
    if args.benchmark: print(json.dumps(benchmark(),indent=2))
    return 0


