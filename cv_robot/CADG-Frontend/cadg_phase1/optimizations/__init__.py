"""Accepted baseline B: exact engineering overlays; coverage Step 2 is absent."""
from contextlib import ExitStack, contextmanager
from . import seed_exact, hoist, handoff, group_stats, component_index, track_votes


@contextmanager
def accepted_frontend(pipeline):
    """Apply the accepted overlays for one pipeline run and restore on exit.

    Component indexing temporarily patches a class method. Run one pipeline per
    process; parallel runs must use separate processes, not threads.
    """
    original_grower = pipeline.podp.seeded_grower
    with ExitStack() as stack:
        seed_exact.install(pipeline.podp)
        stack.callback(setattr, pipeline.podp, 'seeded_grower', original_grower)
        stack.enter_context(hoist.applied(pipeline.gat))
        stack.enter_context(handoff.applied(pipeline.tracker))
        stack.enter_context(group_stats.applied(pipeline.tracker))
        stack.enter_context(component_index.applied(pipeline.podp.seeded_grower))
        stack.enter_context(track_votes.applied(pipeline.podp))
        yield pipeline
