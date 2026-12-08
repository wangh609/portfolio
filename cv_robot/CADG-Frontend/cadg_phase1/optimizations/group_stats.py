"""Batch only comparison/rank statistics; preserve scalar feature arithmetic.

No GPU regrouping, approximate math, data cache, or geometry change. The existing
hoist + shared-input baseline must be installed before applying this experiment.
"""
from contextlib import contextmanager
import math
from pathlib import Path
from types import MethodType
import numpy as np

CHUNK_GROUPS = 256  # CPU scratch bound; never changes inference batch sizes.


def build_group_features(adapter, groups, chunk_groups=CHUNK_GROUPS):
    if not isinstance(chunk_groups,int) or isinstance(chunk_groups,bool) or chunk_groups < 1:
        raise ValueError('chunk_groups must be a positive integer')
    answer=[None]*len(groups);buckets={}
    for i,g in enumerate(groups):
        count=len(g)
        if count<2 or count>5:
            answer[i]=adapter._build_features(g)
        else:
            buckets.setdefault(count,[]).append(i)
    oracle=adapter._feature_oracle
    for count,indices in buckets.items():
        denominator=float(max(1,count-1));log_count=math.log1p(count)
        for start in range(0,len(indices),chunk_groups):
            selected=indices[start:start+chunk_groups];rows=[groups[i] for i in selected]
            descriptor=np.asarray([[max(0,c.descriptor_distance) for c in g] for g in rows],np.float32)
            reprojection=np.asarray([[c.reprojection_error if math.isfinite(c.reprojection_error)
                and c.reprojection_error>=0 else 0.0 for c in g] for g in rows],np.float32)
            depth_valid=np.asarray([[math.isfinite(c.depth_error) and c.depth_error>=0 for c in g]
                                    for g in rows],bool)
            depth=np.asarray([[c.depth_error if valid else 0.0 for c,valid in zip(g,mask)]
                              for g,mask in zip(rows,depth_valid)],np.float32)
            # Axis 1 = target node; axis 2 = peer. Strict < retains tie semantics.
            descriptor_rank=np.sum(descriptor[:,None,:]<descriptor[:,:,None],axis=2)
            reprojection_rank=np.sum(reprojection[:,None,:]<reprojection[:,:,None],axis=2)
            depth_rank=np.sum(depth_valid[:,None,:] & (depth[:,None,:]<depth[:,:,None]),axis=2)
            features=np.zeros((len(rows),count,oracle.input_dimension),np.float32)
            descriptor_mins=np.min(descriptor,axis=1)
            reprojection_mins=np.min(reprojection,axis=1)
            depth_counts=np.sum(depth_valid,axis=1)
            depth_mins=np.min(np.where(depth_valid,depth,np.float32(np.inf)),axis=1)
            for row,g in enumerate(rows):
                # Preserve small per-group reductions exactly, including signed zero.
                des=descriptor[row];rep=reprojection[row];dep=depth[row];dv=depth_valid[row]
                descriptor_min=float(descriptor_mins[row]);reprojection_min=float(reprojection_mins[row])
                depth_min=float(depth_mins[row]) if depth_counts[row] else 0.0
                depth_valid_count=float(depth_counts[row])
                for node,c in enumerate(g):
                    radians=c.orientation*0.017453292519943295
                    features[row,node,:19]=(
                        des[node],(des[node]/100.0)**2,
                        math.log1p(rep[node]),(min(rep[node],50.0)/10.0)**2,
                        math.log1p(dep[node]),min(dep[node],2.0)**2,
                        0.0 if dv[node] else 1.0,float(c.scale_level),
                        math.sin(radians),math.cos(radians),
                        math.log1p(max(0,c.track_length)),math.log1p(max(0,c.keyframe_count)),log_count,
                        des[node]-descriptor_min,rep[node]-reprojection_min,
                        dep[node]-depth_min if dv[node] else 0.0,
                        float(descriptor_rank[row,node])/denominator,
                        float(reprojection_rank[row,node])/denominator,
                        (float(depth_rank[row,node]) if dv[node] else depth_valid_count)/denominator)
                    source=c.source if c.source in oracle.source_names else 'unknown'
                    features[row,node,19+oracle.source_names.index(source)]=1.0
            normalized=((features-oracle._vector('input_mean'))/oracle._vector('input_std')).astype(np.float32)
            for row,index in enumerate(selected):answer[index]=normalized[row]
    return answer


def compile_association(adapter):
    old=adapter.compute_shared
    source=(Path(__file__).resolve().parent/'runtime_patch/association.py').read_text(encoding='utf-8')
    anchor=('    for row, indices in enumerate(group_indices):\n'
            '        group_candidates = [candidates[original] for original in indices]\n'
            '        group_features = self._build_features(group_candidates)\n')
    replacement=('    feature_groups = [[candidates[i] for i in indices] for indices in group_indices]\n'
                 '    feature_rows = _build_group_features(self, feature_groups)\n'
                 '    for row, indices in enumerate(group_indices):\n'
                 '        group_features = feature_rows[row]\n')
    if source.count(anchor)!=1:raise RuntimeError('Unexpected frozen association preparation layout')
    namespace=dict(old.__func__.__globals__,_build_group_features=build_group_features)
    exec(compile(source.replace(anchor,replacement),'batch_stats_association','exec'),namespace)
    return MethodType(namespace['compute_shared'],adapter)


@contextmanager
def applied(tracker):
    adapter=tracker.gat
    if not hasattr(adapter,'compute_shared'):raise RuntimeError('Shared-input baseline required')
    if getattr(adapter,'_group_stats_active',False):raise RuntimeError('Nested batch installation rejected')
    old=adapter.compute_shared;adapter.compute_shared=compile_association(adapter)
    adapter._group_stats_active=True
    try:yield
    finally:
        adapter.compute_shared=old
        del adapter._group_stats_active
