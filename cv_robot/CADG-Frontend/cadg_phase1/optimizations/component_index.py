"""Reuse integer component indices only; preserve all floating-point work.

The original selection body is SHA/AST locked. Exactly two query expressions
are replaced, plus one local lookup construction before the bootstrap loop.
The optimization does not change NMS, bootstrap distances, seed order, or growth.
"""
import ast
import copy
import functools
import __future__
from contextlib import contextmanager
import numpy as np
from .source_lock import source_tree, signature

LOOKUP_NAME='_cadg_component_query_lookup_20261002'
HELPER_NAME='_cadg_build_component_lookup_20261002'


def build_lookup(component_labels, seeds):
    labels=np.asarray(component_labels)
    if labels.ndim!=2 or labels.dtype.kind not in 'iu':
        raise RuntimeError('Expected authoritative 2-D integer component labels')
    # flatnonzero traverses logical C order even for non-contiguous input.
    # Stable sorting preserves argwhere's row-major order inside each label.
    flat=labels.ravel(order='C')
    positions=np.flatnonzero(flat>0)
    values=flat[positions]
    order=np.argsort(values,kind='mergesort')
    positions=positions[order];values=values[order]
    unique,counts=np.unique(values,return_counts=True)
    points={};offset=0;width=labels.shape[1]
    for label,count in zip(unique,counts):
        end=offset+int(count);indices=positions[offset:end]
        rows,columns=np.divmod(indices,width)
        points[int(label)]=np.column_stack((rows,columns))
        offset=end
    by_seed={}
    # Snapshot only GAT/historical seeds already present before bootstrap.
    # Bootstrap processing visits each integer component once: additions to a
    # previous component cannot affect the seeds of a later component.
    for seed in seeds:
        label=int(labels[seed.row,seed.column])
        by_seed.setdefault(label,[]).append(seed)
    return points,by_seed


def transformed_tree(original):
    tree=copy.deepcopy(original);function=tree.body[0];body=function.body
    names={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
    if LOOKUP_NAME in names or HELPER_NAME in names:raise RuntimeError('Query name collision')
    loops=[n for n in body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='label']
    if len(loops)!=1:raise RuntimeError('Unexpected component loop')
    loop=loops[0];replacements=[]
    anchors={
        'points':'np.argwhere(component_labels == label)',
        'component_seeds':'[seed for seed in seeds if component_labels[seed.row, seed.column] == label]'}
    expressions={
        'points':f'{LOOKUP_NAME}[0][label]',
        'component_seeds':f'{LOOKUP_NAME}[1].get(label, []).copy()'}
    for name,expected in anchors.items():
        matches=[n for n in loop.body if isinstance(n,ast.Assign) and len(n.targets)==1 and
                 isinstance(n.targets[0],ast.Name) and n.targets[0].id==name]
        if len(matches)!=1 or ast.unparse(matches[0].value)!=expected:
            raise RuntimeError('Unexpected component query: '+name)
        node=matches[0];replacements.append((node,copy.deepcopy(node.value)))
        node.value=ast.parse(expressions[name],mode='eval').body
    setup=ast.parse(f'{LOOKUP_NAME} = {HELPER_NAME}(component_labels, seeds)').body[0]
    body.insert(body.index(loop),setup)
    # Prove the rest of the source AST is untouched, including nested NMS and
    # floating arithmetic. This proof covers AST, not numerical runtime tests.
    restored=copy.deepcopy(tree)
    rbody=restored.body[0].body
    rbody[:]=[n for n in rbody if not (isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==LOOKUP_NAME)]
    rloop=next(n for n in rbody if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='label')
    for node in rloop.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in anchors:
            node.value=ast.parse(anchors[node.targets[0].id],mode='eval').body
    if signature(restored)!=signature(original):raise RuntimeError('Non-query AST changed')
    return tree


def compile_selection(original):
    tree=source_tree(original)
    lock='5b0ba6d087c2f30a67e61371cf07142369cb1450e9f88e6454c05d946abdccbd'
    if signature(tree)!=lock:raise RuntimeError('Frozen seed-selection AST changed')
    tree=transformed_tree(tree)
    namespace=dict(original.__globals__)
    if HELPER_NAME in namespace:raise RuntimeError('Helper global collision')
    namespace[HELPER_NAME]=build_lookup
    exec(compile(ast.fix_missing_locations(tree),'<component_query_index>','exec',
        flags=__future__.annotations.compiler_flag,dont_inherit=True),namespace)
    result=namespace[original.__name__]
    result.__defaults__=original.__defaults__;result.__kwdefaults__=original.__kwdefaults__
    return functools.update_wrapper(result,original)


@contextmanager
def applied(grower):
    # Process-isolated experiment: only a reversible in-memory base selection
    # substitution. Keep Step 1's cache wrapper and optimized grow/snap/project.
    base=type(grower).__bases__[0]
    from cadg_phase1.seeded_growth import SeededSurfaceGrower
    if base is not SeededSurfaceGrower:raise RuntimeError('Install accepted Step 1 before component indexing')
    if getattr(base,'_component_index_active_20261002',False):raise RuntimeError('Nested component patch rejected')
    original=base._select_seeds
    candidate=compile_selection(original)
    base._select_seeds=candidate;base._component_index_active_20261002=True
    try:yield
    finally:
        base._select_seeds=original
        del base._component_index_active_20261002
