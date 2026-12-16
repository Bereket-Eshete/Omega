"""Exercise graph constraints independently of retrieval and the MeTTa bridge."""
from pathlib import Path

import pytest


def frame(fid, task=None, *, parent='UNKNOWN', needs=None):
    return dict(frameID=fid, parentID=parent, status='Active',
                deliverable=task or (f'Requires {needs}' if needs else f'Inspect {fid}'))


@pytest.fixture
def compose(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'plugins/context'))
    import frame_algebra

    def run(query, *frames, existing=(), limit=5, retrieved=None):
        candidates = {f['frameID']: f for f in frames}
        allowed = {'SubgoalOf', 'ParentOf', 'DependsOn', 'Blocks', 'RelatedButSeparate',
                   'SameProject', 'SameFailureCluster'}
        edges = frame_algebra.compose(
            query, candidates, set(candidates) if retrieved is None else retrieved,
            allowed, '', limit, existing=iter(existing))
        return [(e['frameID1'], e['class'], e['frameID2']) for e in edges]

    return run


@pytest.mark.parametrize('query,candidate,forward,inverse', [
    (frame('Q', parent='P'), frame('P'), 'SubgoalOf', 'ParentOf'),
    (frame('Q'), frame('P', parent='Q'), 'ParentOf', 'SubgoalOf'),
    (frame('Q', needs='P'), frame('P'), 'DependsOn', 'Blocks'),
    (frame('Q'), frame('P', needs='Q'), 'Blocks', 'DependsOn'),
])
def test_normalized_paths_guard_cycles_without_creating_shortcuts(
        compose, query, candidate, forward, inverse):
    direct = [('Q', forward, 'P')]
    # Only the return path P -> X -> Q closes a cycle with the direct edge.
    assert compose(query, candidate, existing=[('P', inverse, 'Q')]) == direct
    path = [('P', forward, 'X'), ('Q', inverse, 'X')]
    assert compose(query, candidate, existing=path) == []
    assert compose(query, candidate, frame('X'), existing=path[:1]) == direct


@pytest.mark.parametrize('field,forward,inverse', [
    ('parent', 'SubgoalOf', 'ParentOf'),
    ('needs', 'DependsOn', 'Blocks'),
])
def test_withhold_every_new_edge_in_cycle_before_limiting(compose, field, forward, inverse):
    # Q -> P and A -> Q close the saved P -> A path. B -> Q remains valid.
    query = frame('Q', **{field: 'P'})
    p, a, b = frame('P'), frame('A', **{field: 'Q'}), frame('B', **{field: 'Q'})
    for first, second in [(p, a), (a, p)]:
        assert compose(query, first, second, b, existing=[('P', forward, 'A')], limit=1) == [
            ('Q', inverse, 'B')]


def test_hierarchy_and_dependencies_use_separate_graphs(compose):
    prior = [('P', 'DependsOn', 'Q'), ('D', 'SubgoalOf', 'Q')]
    result = compose(frame('Q', parent='P', needs='D'), frame('P'), frame('D'), existing=prior)
    assert set(result) == {('Q', 'SubgoalOf', 'P'), ('Q', 'DependsOn', 'D')}


def test_only_live_neighbors_bypass_retrieval(compose):
    project = {'entries': [('project', 'Oak')]}
    query = frame('Q', parent='P', needs='D') | project
    result = compose(query, frame('P'), frame('C', parent='Q'), frame('D'), frame('B', needs='Q'),
                     frame('X') | project, retrieved=set(), existing=[('Q', 'SubgoalOf', 'X')])
    assert set(result) == {('Q', 'SubgoalOf', 'P'), ('Q', 'ParentOf', 'C'),
                           ('Q', 'DependsOn', 'D'), ('Q', 'Blocks', 'B')}


@pytest.mark.parametrize('field,relation', [('parent', 'SubgoalOf'), ('needs', 'DependsOn')])
def test_conflicting_directions_veto_shared_project_fallback(compose, field, relation):
    project = {'entries': [('project', 'Oak')]}
    q = frame('Q', **{field: 'P'}) | project
    p = frame('P', **{field: 'Q'}) | project
    assert compose(q, p) == []
    assert compose(q, frame('P') | project) == [('Q', relation, 'P')]


def test_shared_keys_do_not_make_published_labels_transitive(compose):
    a, b, c = [frame(fid) | {'entries': [('project', 'Oak'), ('incident', incident)]}
               for fid, incident in [('A', 'I1'), ('B', 'I2'), ('C', 'I1')]]
    assert compose(a, b) == [('A', 'SameProject', 'B')]
    assert compose(b, c) == [('B', 'SameProject', 'C')]
    assert compose(a, c) == [('A', 'SameFailureCluster', 'C')]


def test_prior_separation_only_vetoes_the_same_ordered_pair(compose):
    prior = [('Q', 'RelatedButSeparate', 'P'), ('A', 'RelatedButSeparate', 'Q')]
    result = compose(frame('Q'), frame('P', parent='Q'), frame('A', parent='Q'), existing=prior)
    assert [edge for edge in result if edge[1] != 'RelatedButSeparate'] == [('Q', 'ParentOf', 'A')]


@pytest.mark.parametrize('retrieved', [{'A', 'B'}, {'A'}, {'B'}])
def test_shortlist_cannot_choose_between_two_plans(compose, retrieved):
    child = frame('C', 'Build the search page')
    a = frame('A', 'Plan the public site including the search page')
    b = frame('B', 'Plan the admin site including the search page')
    assert compose(child, a, b, retrieved=retrieved) == []


def test_inverse_ownership_also_checks_for_other_parents(compose):
    child = frame('C', 'Build the search page')
    a = frame('A', 'Plan the public site including the search page')
    b = frame('B', 'Plan the admin site including the search page')
    assert compose(b, child) == [('B', 'ParentOf', 'C')]
    assert compose(b, child, a, retrieved={'C'}, existing=[('C', 'SubgoalOf', 'A')]) == []


@pytest.mark.parametrize('hidden', [False, True], ids=['visible', 'hidden'])
@pytest.mark.parametrize('task,plan,rival', [
    ('Fix the gate in the Lyra garden', 'Plan landscaping including the gate in the Lyra garden',
     'Build the garden for Lyra'),
    ('Implement receipt generation for Pine', 'Plan checkout including receipt generation for Pine',
     'Build the kiosk for Pine. It must produce receipts.'),
], ids=['named-plan', 'responsibility'])
def test_ownership_checks_all_evidence_paths(compose, task, plan, rival, hidden):
    child, a, b = frame('Q', task), frame('A', plan), frame('B', rival)
    assert compose(child, a) == [('Q', 'SubgoalOf', 'A')]
    assert compose(child, b) == [('Q', 'SubgoalOf', 'B')]
    # Two rivals on the same path cannot prove ownership, but both still compete.
    if hidden:
        assert compose(child, a, b, frame('C', rival), retrieved={'A'}) == []
    else:
        assert compose(child, a, b) == []


def test_qualified_claim_can_block_an_including_plan(compose):
    child = frame('Q', 'Implement receipt generation for Pine')
    plan = frame('A', 'Plan checkout including receipt generation for Pine')
    rival = frame('B', 'Build the kiosk for Pine. It must produce receipts for guests.')
    assert compose(child, plan, rival, retrieved={'A'}) == []


def test_direct_and_qualified_titles_compete_for_the_same_operation(compose):
    child = frame('Q', 'Implement login as part of the Elm portal')
    plan = frame('A', 'Build the portal for Elm')
    assert compose(child, plan, frame('B', 'Build the Elm portal'), retrieved={'A'}) == []
    assert compose(child, plan, frame('B', 'Test the Elm portal')) == [('Q', 'SubgoalOf', 'A')]


def test_same_title_on_another_child_cannot_remove_a_competing_plan(compose):
    child = frame('Q', 'Fix the gate in the Lyra garden')
    plan = frame('A', 'Build the garden for Lyra')
    rival = frame('B', 'Plan landscaping including the gate in the Lyra garden')
    other = frame('C', 'Test the gate in the Lyra garden')
    assert compose(child, plan, rival, other, retrieved={'A'}) == []


def test_explicit_parent_then_recorded_step_outrank_competing_plans(compose):
    task = 'Build the search page'
    a = frame('A', 'Plan the public site including the search page')
    b = frame('B', 'Plan the admin site including the search page') | {'entries': [('step', task)]}
    assert compose(frame('Q', task, parent='A'), a, b, retrieved={'B'}) == [('Q', 'SubgoalOf', 'A')]
    assert compose(frame('Q', task), a, b, retrieved={'A'}) == [('Q', 'SubgoalOf', 'B')]


def test_distinct_children_can_share_a_parent(compose):
    plan = frame('Q', 'Build the garden for Lyra')
    gate = frame('A', 'Fix the gate in the Lyra garden')
    pond = frame('B', 'Add a pond to the Lyra garden')
    assert set(compose(plan, gate, pond)) == {('Q', 'ParentOf', 'A'), ('Q', 'ParentOf', 'B')}


@pytest.mark.parametrize('task,candidate', [
    ('Review for project Blue.Hive', 'Plan for project Blue.Purple'),
    ('Fix incident A-123.1', 'Investigate incident A-123.2'),
    ('Write minutes for project Oak, unrelated to A', 'Plan rollout for project Oak'),
], ids=['project', 'incident', 'disjoint'])
def test_partial_keys_and_disjoint_work_do_not_grant_reference_access(compose, task, candidate):
    assert compose(frame('Q', task), frame('A', candidate)) == []
