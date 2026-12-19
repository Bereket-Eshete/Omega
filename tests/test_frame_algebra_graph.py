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


def test_missing_project_cannot_break_a_tie_between_file_producers(compose):
    task = 'A histogram of sign-in failures requires access.ndjson as input.'
    query = frame('Q', task)
    output = {'status': 'Completed', 'entries': [('output', 'access.ndjson')]}
    export = frame('P', 'Export sign-in attempts for project Nimbus') | output
    other = frame('R', 'Export sign-in attempts') | output
    assert compose(query, export) == []
    assert compose(query, other) == [('Q', 'DependsOn', 'R')]
    assert compose(query, other, export, retrieved={'R'}) == []
    assert compose(other, query, export, retrieved={'Q'}) == []
    scoped = frame('Q', 'For project Nimbus, ' + task)
    assert compose(scoped, other, export, retrieved=set()) == [('Q', 'DependsOn', 'P')]
    assert compose(export, scoped, other, retrieved=set()) == [('P', 'Blocks', 'Q')]


def test_ambiguous_output_cannot_select_a_parent_by_elimination(compose):
    output = {'entries': [('output', 'layout.html')]}
    builder = frame('B', 'Build the dashboard') | output
    tester = frame('T', 'Test the dashboard for project Elm') | output
    child = frame('Q', 'Implement the sidebar as part of layout.html')
    assert compose(child, builder, tester, retrieved={'B'}) == []
    plan = frame('P', 'Plan a portal including Q')
    assert compose(child, builder, tester, plan, retrieved={'P'}) == []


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


@pytest.mark.parametrize('task', [
    'For project Nimbus, implement session expiry as part of the authentication system.',
    'Implement session expiry as part of the authentication system for project Nimbus.',
    'For project Nimbus, implement session expiry within the authentication system.',
])
def test_project_qualifier_preserves_assignment_and_plan_roles(compose, task):
    child = frame('Q', task)
    plan = frame('P', 'Build an authentication system for project Nimbus from schema.sql.')
    tests = frame('T', 'For project Nimbus, test the authentication system')
    removal = frame('D', 'Delete the authentication system for project Nimbus')
    rival = frame('R', 'For project Nimbus, build the authentication system')
    unknown = frame('U', 'Create the authentication system for project Nimbus')
    assert compose(child, plan, tests, retrieved={'P'}) == [('Q', 'SubgoalOf', 'P')]
    assert compose(plan, child) == [('P', 'ParentOf', 'Q')]
    assert compose(child, tests) == [('Q', 'SameProject', 'T')]
    assert compose(child, removal) == [('Q', 'SameProject', 'D')]
    for other in (rival, unknown):
        assert compose(child, plan, other, retrieved={'P'}) == [('Q', 'SameProject', 'P')]
    assert compose(child, frame('X', 'Build the authentication system for project Pine')) == []


def test_named_output_identifies_a_parent_without_a_plan_role(compose):
    child = frame('Q', 'Implement the sidebar as part of layout.html')
    assert compose(child, frame('P', 'Create layout.html')) == [('Q', 'SubgoalOf', 'P')]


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


def test_scoped_step_preserves_operation_object_and_ownership(compose):
    plan = frame('P', 'Plan the release for project Elm') | {'entries': [('step', 'Publish Draft.csv')]}
    child = frame('Q', 'For project Elm, publish Draft.csv')
    assert compose(child, plan, retrieved=set()) == [('Q', 'SubgoalOf', 'P')]
    assert compose(plan, child) == [('P', 'ParentOf', 'Q')]
    assert compose(frame('Q', 'Publish Draft.csv for project Elm'), plan) == [('Q', 'SubgoalOf', 'P')]
    for task in ('publish draft.csv', 'delete Draft.csv', 'publish Draft.csv tomorrow'):
        assert compose(frame('Q', f'For project Elm, {task}'), plan, retrieved=set()) == []
    for task in ('Publish Draft.csv', 'Publish Draft.csv for project Ash'):
        assert compose(frame('Q', task), plan) == []

    rival = frame('R', 'Organize files for project Elm') | {'entries': [('step', 'Publish Draft.csv for project Elm')]}
    assert compose(child, plan, rival, retrieved={'P'}) == [('Q', 'SameProject', 'P')]
    conflicting = rival | {'entries': [('step', 'Publish Draft.csv'), ('project', 'Ash')]}
    assert compose(child, plan, conflicting, retrieved={'P'}) == [('Q', 'SameProject', 'P')]
    other = plan | {'entries': [('step', 'Publish report for project Elm West')]}
    assert compose(frame('Q', 'For project Elm, publish report West'), other, retrieved=set()) == []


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


@pytest.mark.parametrize('instruction', [
    'Keep this separate from P.', 'Keep this separate from the catalog.', 'Do not use P.',
])
def test_isolation_after_a_task_only_excludes_the_named_frame(compose, instruction):
    query = frame('Q', f'Build a portal for project Elm. {instruction}')
    catalog = frame('P', 'Build a catalog for project Elm')
    other = frame('R', 'Build a dashboard for project Elm')
    assert compose(query, catalog, other) == [('Q', 'RelatedButSeparate', 'P')]


@pytest.mark.parametrize('instruction', [
    'Keep this separate from the schedule.', 'Keep the two tenants isolated.',
    'Do not keep the two isolated.',
])
def test_unresolved_isolation_does_not_exclude_the_whole_project(compose, instruction):
    query = frame('Q', f'Build a portal for project Elm. {instruction}')
    assert compose(query, frame('P', 'Build a catalog for project Elm')) == []
