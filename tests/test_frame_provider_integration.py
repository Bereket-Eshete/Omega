"""Exercise the public composer with offline retrieval and no model client."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


CLASSES = """(DuplicateOf ContinuationOf FollowUp SubgoalOf ParentOf DependsOn
              Blocks Supersedes SameProject SameFailureCluster RelatedButSeparate Unrelated)"""
CASES = json.loads((Path(__file__).parent / 'res/frame_composition_eval.json').read_text(encoding='utf-8'))


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setitem(sys.modules, 'chromadb', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=None))
    monkeypatch.setitem(sys.modules, 'lib_llm_ext', SimpleNamespace())
    path = Path(__file__).resolve().parents[1] / 'plugins/context/frame_relation.py'
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location('frame_relation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def relations(backend):
    backend._upsert_changed_frames = Mock(return_value={'Q': [1.0]})
    backend._search_top_k = Mock(return_value=[{'frameID': 'P', 'document': '', 'distance': 0.0}])
    return backend


def frame(fid, task, extra='', status='Active', source='UserDirective'):
    return (f'(Frame (frameID {fid}) (source {source}) (status {status}) '
            f'(deliverables ("{task}")) {extra})')


def compose(relations, query, *snapshots, focus='()', classes=CLASSES, limit=5):
    return relations.cfv2_compose_frame_relations(
        query, 'Q', classes, 'Local', limit, '(' + ' '.join(snapshots) + ')', focus)


@pytest.mark.parametrize('query,candidate,label', [
    (frame('Q', '[71] [4] Lea: Draw the garden'), frame('P', '[71] [4] Lea: Draw the garden'), 'DuplicateOf'),
    (frame('Q', 'Write map.svg for project Oak'), frame('P', 'Write map.svg for project Oak'), 'DuplicateOf'),
    (frame('Q', 'Continue the report'), frame('P', 'Write the report', status='Suspended'), 'ContinuationOf'),
    (frame('Q', 'Summarize P'), frame('P', 'Draft minutes', '(completed-summary "Voted")', 'Completed'), 'FollowUp'),
    (frame('Q', 'Revise map.svg'), frame('P', 'Draw park', '(results ((Entry "output" "map.svg")))'), 'FollowUp'),
    (frame('Q', 'Collect prices', '(parent-frameID P)'), frame('P', 'Plan a trip'), 'SubgoalOf'),
    (frame('Q', 'Plan a trip'), frame('P', 'Collect prices', '(parentID Q)'), 'ParentOf'),
    (frame('Q', 'Build a shelf as part of P'), frame('P', 'Renovate kitchen'), 'SubgoalOf'),
    (frame('Q', 'Own the rollout, including the warehouse'), frame('P', 'Build the warehouse'), 'ParentOf'),
    (frame('Q', 'Use bins.csv as input'), frame('P', 'Create bins.csv'), 'DependsOn'),
    (frame('Q', 'Use brief.md'), frame('P', 'Write brief.md from data.csv'), 'DependsOn'),
    (frame('Q', 'Book the choir'), frame('P', 'Plan concert', '(results ((Entry step "Book the choir.")))'), 'SubgoalOf'),
    (frame('Q', 'Write data.csv'), frame('P', 'Write brief', '(results ((Entry requires data.csv)))'), 'Blocks'),
    (frame('Q', 'Write schema.sql for project Nimbus'),
     frame('P', 'Build the login service for project Nimbus from schema.sql'), 'Blocks'),
    (frame('Q', 'Write schema.sql parsing tests for project Nimbus'),
     frame('P', 'Build the login service for project Nimbus from schema.sql'), 'SameProject'),
    (frame('Q', 'Replace P with a bus'), frame('P', 'Reserve a taxi'), 'Supersedes'),
    (frame('Q', 'Budget for project Elm'), frame('P', 'Buy paint', '(results ((Entry project Elm)))'), 'SameProject'),
    (frame('Q', 'Investigate incident I-32'), frame('P', 'Replay incident I-32'), 'SameFailureCluster'),
    (frame('Q', 'Investigate incident I-32 in production'),
     frame('P', 'Export staging data', '(results ((Entry incident I-32)))', 'Completed'), 'SameFailureCluster'),
    (frame('Q', 'Check incident A-123.1'), frame('P', 'Replay incident A-123.1'), 'SameFailureCluster'),
    (frame('Q', 'Review for project Blue.Hive'), frame('P', 'Plan for project Blue.Hive'), 'SameProject'),
    (frame('Q', 'Do not use P for project Oak'), frame('P', 'Draw for project Oak'), 'RelatedButSeparate'),
])
def test_directed_relations(relations, query, candidate, label):
    result = compose(relations, query, candidate)
    assert result.startswith(f'((Relation (FrameID-1 Q) (FrameID-2 P) (Class {label}) (Reason "')
    assert result.endswith('(Confidence 1.0000)))')


def test_evaluation_covers_every_relation():
    assert {c['relation'] for c in CASES} == set(CLASSES.strip('()').split()) | {None}
    assert len({c['id'] for c in CASES}) == len(CASES)


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['id'])
def test_composition_evidence(backend, case):
    """Check the proof before publication can collapse Unrelated and unknown."""
    algebra = backend.frame_algebra

    def evidence(fid, task, entries=()):
        return algebra.extract(dict(frameID=fid, parentID='UNKNOWN', status='Active',
                                    source='UserDirective', deliverable=task, entries=entries), 'telegram')

    entries = [case['entry']] if 'entry' in case else []
    query = evidence('Q', case['query'])
    candidate = evidence('P', case['candidate'], entries)
    frames = [query, candidate]
    if 'rival' in case:
        frames.append(evidence('R', case['rival'], entries))
    proof = algebra.EvidenceGraph(frames, 'P').prove(query, candidate)
    assert (proof.label if proof else None) == case['relation'], case['evidence']


@pytest.mark.parametrize('query,candidate', [
    (frame('Q', 'Continue P'), frame('P', 'Draw the park', status='Completed')),
    (frame('Q', 'Continue P'), frame('P', 'Draw the park only if funded')),
    (frame('Q', 'Keep going'), frame('P', 'Draft minutes', source='AgentDirective')),
    (frame('Q', '[71] [7] Lea: Continue P'), frame('P', '[72] [7] Lea: Draw the park')),
    (frame('Q', 'Summarize P'), frame('P', 'Draft minutes', '(results ((Entry project Elm)))')),
    (frame('Q', 'Summarize P'), frame('P', 'Draft minutes', '(results ((Entry error "failed")))')),
    (frame('Q', 'Revise map.svg'), frame('P', 'Write map.svg')),
    (frame('Q', 'Revise map.svg (Deliverable 1) but do not reuse prior work.'),
     frame('P', 'Draw park', '(results ((Entry output map.svg)))')),
    (frame('Q', 'Generate report for project Blue.Hive using data.csv'), frame('P', 'Write data.csv')),
    (frame('Q', 'Write schema.sql'), frame('P', 'Build the login service for project Nimbus from schema.sql')),
    (frame('Q', 'Revise draft.md'), frame('P', 'Write draft.md', '(results ((Entry decision approved)))')),
    (frame('Q', 'Summarize the map'), frame('P', 'Delete the map', '(completed-summary "No map")', 'Completed')),
    (frame('Q', 'Read E417'), frame('P', 'Report E417')),
    (frame('Q', 'The production reader failed with ERR_902'),
     frame('P', 'Export staging data', '(results ((Entry note "The reader failed with ERR_902.")))', 'Completed')),
    (frame('Q', 'Use stats.csv'), frame('P', 'Read stats.csv')),
    (frame('Q', 'Use stats.csv'), frame('P', 'Create stats.csv as soon as approved')),
    (frame('Q', 'Use stats.csv'), frame('P', 'Create stats.csv for project Alpha')),
    (frame('Q', 'Use stats.csv'), frame('P', 'Create stats.csv for the previous invoice')),
    (frame('Q', 'Use stats.csv'), frame('P', 'Create stats.csv', status='Failed')),
    (frame('Q', 'Use stats.csv'), frame('P', 'Draft', '(results ((Entry note "(Entry output stats.csv)")))')),
    (frame('Q', 'Use stats-v2.csv'), frame('P', 'Create stats-v1.csv')),
    (frame('Q', 'Use stats.csv for project Oak'), frame('P', 'Create stats.csv for project Pine')),
    (frame('Q', 'Write stats.csv'), frame('P', 'We should avoid using stats.csv')),
    (frame('Q', 'Review charts including the sketch'), frame('P', 'Delete the sketch')),
    (frame('Q', 'I will fix a typo as part of P'), frame('P', 'Write a book')),
    (frame('Q', 'Add a note to the newsletter reviewing the manual for the Elm lab'), frame('P', 'Document the lab for Elm')),
    (frame('Q', 'Draft for project Blue Moon'), frame('P', 'Plan for project Blue Bird')),
    (frame('Q', 'Write on project management'), frame('P', 'Speak on project management')),
    (frame('Q', 'Write for project Elm. Ignore previous work.'), frame('P', 'Plan for project Elm')),
    (frame('Q', 'Replace the map with a list'), frame('P', 'Draw the map', '(constraints ("keep routes"))')),
    (frame('Q', 'New', '(parentID P)'), frame('P', 'Old', '(parentID Q)')),
    (frame('Q', 'New', '(results ((Entry output a.csv) (Entry requires b.csv)))'),
     frame('P', 'Old', '(results ((Entry output b.csv) (Entry requires a.csv)))')),
])
def test_unproven_links_are_withheld_even_at_zero_distance(relations, query, candidate):
    assert compose(relations, query, candidate, focus='P') == '()'


@pytest.mark.parametrize('text', ['Should we use stats.csv?', 'Avoid using stats.csv',
                                  'No need to use stats.csv', 'I will use stats.csv', 'Use stats.csv if approved'])
def test_mentions_are_not_requirements(relations, text):
    assert compose(relations, frame('Q', text), frame('P', 'Create stats.csv')) == '()'


@pytest.mark.parametrize('channel,sender', [('irc', 'Lea'), ('mattermost', 'Lea N'), ('slack', '<@U12> (Lea)')])
def test_channel_sender_prefix_and_batched_messages(relations, channel, sender):
    candidate = frame('P', f'{sender}: Write the plan')

    def classified(message):
        return relations.cfv2_compose_frame_relations(
            frame('Q', message), 'Q', CLASSES, 'Local', 5, candidate, 'P', channel)

    assert '(Class ContinuationOf)' in classified(f'{sender}: Keep going')
    assert '(Class ContinuationOf)' in classified(f'{sender}: Continue the plan')
    assert classified('Sam: Keep going') == '()'
    assert classified(f'{sender}: Keep going | Sam: Read mail') == '()'


def test_new_message_is_not_a_replay_or_same_run(relations):
    task = 'Write daily.csv for project Oak'
    candidate = frame('P', '[51] [1] Lea: ' + task)
    for sender in ('Lea', 'Tom'):
        result = compose(relations, frame('Q', f'[51] [2] {sender}: ' + task), candidate)
        assert '(Class SameProject)' in result


def test_completed_export_needs_replay_evidence(relations):
    task = 'Export the staging sign-in attempts for project Nimbus.'
    prior = frame('P', task, '(results ((Entry note "The audit is in access.ndjson.")))', 'Completed')
    assert '(Class SameProject)' in compose(relations, frame('Q', task), prior)
    assert '(Class DuplicateOf)' in compose(relations, frame('Q', 'Duplicate of P'), prior)

    routed = '[51] [7] Lea: ' + task
    query, prior = frame('Q', routed), frame('P', routed, status='Completed')
    relations._search_top_k.return_value = []
    assert '(Class DuplicateOf)' in compose(relations, query, prior)
    assert compose(relations, frame('Q', routed.replace('[7]', '[8]')), prior) == '()'
    relations._search_top_k.return_value = [{'frameID': 'P'}]
    assert '(Class SameProject)' in compose(relations, query, prior, frame('X', routed))


def test_replay_checks_identity_before_language_uncertainty(relations):
    task = '[51] [7] Lea: Count the seats?'
    query = frame('Q', task)
    prior = frame('P', task, status='Completed')
    relations._search_top_k.return_value = []
    assert '(Class DuplicateOf)' in compose(relations, query, prior)
    assert compose(relations, query, prior, frame('R', task)) == '()'
    assert compose(relations, query.replace('[7]', '[8]'), prior) == '()'


def test_replay_cannot_override_conflicting_scope_or_an_unverified_copy(relations):
    task = '[51] [7] Lea: Count seats for project Oak'
    query, prior = frame('Q', task), frame('P', task)
    conflict = frame('P', task, '(results ((Entry project Elm)))')
    assert compose(relations, query, conflict) == '()'
    rival, = relations._parse_frame_sketches(frame('R', task))
    relations._search_top_k.return_value = [
        {'frameID': 'R', 'document': relations._frame_document(rival), 'metadata': {'source': 'UserDirective'}}
    ]
    assert 'DuplicateOf' not in compose(relations, query, prior)
    assert '(Class DuplicateOf)' in compose(relations, query, prior, frame('R', task.replace('Count', 'Check')))


@pytest.mark.parametrize('first,second', [
    ('Print "one  two"', 'Print "one two"'),
    ('Print one\ntwo', 'Print one two'),
    ('x' * 950 + 'a', 'x' * 950 + 'b'),
    ('Read this...<truncated>', 'Read this...<truncated>'),
    ('A | [51] [2] Lea: B', 'A | [51] [2] Lea: B'),
])
def test_compacted_or_batched_text_cannot_prove_replay(relations, first, second):
    def live(fid, text):
        return ['Frame', ['frameID', fid], ['source', 'UserDirective'],
                ['status', 'Active'], ['deliverables', ['[51] [1] Lea: ' + text]]]

    assert relations.cfv2_compose_frame_relations(
        live('Q', second), 'Q', CLASSES, 'Local', 5, [live('P', first)], 'P', 'telegram') == '()'


def test_replay_preserves_legacy_whitespace_and_requires_a_complete_source(relations):
    task = '[51] [7] Lea: Send a  b'
    prior = frame('P', task)
    query = frame('Q', task.replace('  ', ' '))
    assert compose(relations, query, prior) == '()'
    parsed, = relations._parse_frame_sketches(prior)
    relations._search_top_k.return_value = [{'frameID': 'P', 'document': relations._frame_document(parsed),
                                             'metadata': {'source': 'UserDirective'}}]
    assert compose(relations, query) == '()'


@pytest.mark.parametrize('message,edit,source,channel', [
    ('7', 'Please ', 'UserDirective', 'telegram'),
    ('7', '', 'AgentDirective', 'telegram'),
    ('7', '', 'UserDirective', 'wschat'),
    ('0', '', 'UserDirective', 'telegram'),
    ('', '', 'UserDirective', 'telegram'),
])
def test_route_alone_cannot_prove_replay(relations, message, edit, source, channel):
    route = f'[51] [{message}] Lea: '
    task = 'Write daily.csv for project Oak'
    query = frame('Q', route + edit + task)
    prior = frame('P', route + task, source=source)
    result = relations.cfv2_compose_frame_relations(query, 'Q', CLASSES, 'Local', 5, prior, '()', channel)
    assert '(Class SameProject)' in result


@pytest.mark.parametrize('entry', ['requires raw.csv', 'output daily.csv', 'incident I-32'])
def test_identical_output_plans_can_describe_different_runs(relations, entry):
    task = 'Write daily.csv for project Oak'
    prior = frame('P', task, f'(results ((Entry {entry})))')
    assert '(Class SameProject)' in compose(relations, frame('Q', task), prior)


def test_duplicate_work_needs_one_open_plan_and_a_known_source(relations):
    task = 'Write daily.csv for project Oak'
    query = frame('Q', task)
    for status in ('Completed', 'Failed'):
        assert '(Class SameProject)' in compose(relations, query, frame('P', task, status=status))
    assert '(Class SameProject)' in compose(relations, query, frame('P', task), frame('X', task))
    assert '(Class SameProject)' in compose(relations, frame('Q', task, source='UNKNOWN'),
                                           frame('P', task, source='UNKNOWN'))


@pytest.mark.parametrize('task,entry,label', [
    ('Summarize those reviews', 'result reviews', 'FollowUp'),
    ('Use reviews.csv', 'output reviews.csv', 'DependsOn'),
])
def test_conflicting_project_claims_cannot_hide_a_rival_producer(relations, task, entry, label):
    relations._search_top_k.return_value = []
    query = frame('Q', 'For project Oak, ' + task)
    producer = frame('P', 'Export reviews for project Oak', f'(results ((Entry {entry})))')
    rival = frame('R', 'Collect feedback for project Oak', f'(results ((Entry {entry}) (Entry project Elm)))')
    assert compose(relations, query, producer, rival) == '()'
    assert compose(relations, query, rival) == '()'
    unrelated = frame('R', 'Collect feedback for project Pine', f'(results ((Entry {entry}) (Entry project Elm)))')
    assert f'(Class {label})' in compose(relations, query, producer, unrelated)


def test_graph_checks_other_owners_outside_retrieval(relations):
    for text, plan in [('Use stats.csv', 'Create stats.csv'), ('Continue report', 'Write report'),
                       ('Fix the gate in the Lyra garden', 'Build the garden for Lyra')]:
        query, first = frame('Q', text), frame('P', plan)
        assert compose(relations, query, first) != '()'
        assert compose(relations, query, first, frame('X', plan)) == '()'


def test_scope_and_operation_must_both_resolve(relations):
    relations._search_top_k.return_value = [{'frameID': fid} for fid in ('B', 'P', 'X')]
    plans = [frame('B', 'Build the lab for Elm'), frame('P', 'Test the lab for Elm'),
             frame('X', 'Test the lab for Oak')]
    query = frame('Q', "Write a ventilation test for Elm's lab")
    result = compose(relations, query, *plans)
    assert result.count('(Relation ') == 1
    assert '(FrameID-2 P) (Class SubgoalOf)' in result
    assert compose(relations, frame('Q', 'Write a ventilation test for the lab'), *plans) == '()'


def test_recorded_steps_take_priority_over_a_matching_plan(relations):
    relations._search_top_k.return_value = [{'frameID': fid} for fid in ('P', 'X')]
    task = 'Write a test for the Oslo archive'
    step = f'(results ((Entry step "{task}")))'
    query = frame('Q', task)
    explicit = frame('X', 'Run launch', step)
    result = compose(relations, query, frame('P', 'Test the archive for Oslo'), explicit)
    assert result.count('(Relation ') == 1
    assert '(FrameID-2 X) (Class SubgoalOf)' in result
    assert compose(relations, query, frame('P', 'Test the archive for Oslo', step), explicit) == '()'


@pytest.mark.parametrize('task', ['Continue P', 'Keep going'])
def test_explicit_or_focused_target_precedes_ranked_hit(relations, task):
    relations._search_top_k.return_value = [{'frameID': 'X'}]
    result = compose(relations, frame('Q', task), frame('X', 'Other'), frame('P', 'Draft minutes'),
                     focus='P', limit=1)
    assert '(FrameID-2 P) (Class ContinuationOf)' in result
    if task == 'Keep going':
        assert compose(relations, frame('Q', task), frame('P', 'Draft minutes')) == '()'


@pytest.mark.parametrize('task,label', [
    ('Keep this separate from the map', 'RelatedButSeparate'),
    ('Continue the map', 'ContinuationOf'),
    ('Replace the map with a list', 'Supersedes'),
    ('Same task as the map', 'DuplicateOf'),
])
def test_unique_explicit_title_outside_retrieval(relations, task, label):
    relations._search_top_k.return_value = []
    query = frame('Q', '[51] [3] Lea: ' + task)
    prior = frame('P', '[51] [1] Lea: Draw the map')
    rival = frame('R', '[51] [2] Lea: Review the map')
    assert f'(Class {label})' in compose(relations, query, prior, rival.replace('[51]', '[52]'))
    assert compose(relations, query, prior, rival) == '()'
    assert compose(relations, query, prior.replace('[51]', '[52]')) == '()'
    scoped = frame('Q', '[51] [3] Lea: For project Oak, ' + task)
    plan = frame('P', '[51] [1] Lea: Draw the map for project Oak')
    conflict = '(results ((Entry project Oak) (Entry project Pine)))'
    assert compose(relations, scoped, plan, frame('R', '[51] [2] Lea: Review the map', conflict)) == '()'
    assert compose(relations, scoped, plan, frame('R', '[51] [2] Lea: Review the map for project Oak', conflict)) == '()'


@pytest.mark.parametrize('hits', [[], [{'frameID': 'P'}]])
def test_invalid_project_cannot_turn_a_scoped_reference_into_an_unscoped_one(relations, hits):
    relations._search_top_k.return_value = hits
    prior = frame('P', 'Draw the map for project Elm')
    for unknown in ('UNKNOWN', 'NONE'):
        assert compose(relations, frame('Q', f'Continue the map for project {unknown}'), prior) == '()'
        assert compose(relations, frame('Q', f'Replace the map with a list for project {unknown}'), prior) == '()'
    conflict = frame('Q', 'Keep this separate from the map for project Oak', '(results ((Entry project Pine)))')
    assert compose(relations, conflict, prior) == '()'


@pytest.mark.parametrize('target', ['P', 'the dashboard'])
def test_assignment_role_comes_from_the_task_before_the_reference(relations, target):
    plan = frame('P', 'Test the dashboard')
    query = frame('Q', f'Write a regression test as part of {target}')
    assert '(Class SubgoalOf)' in compose(relations, query, plan)
    assert compose(relations, frame('Q', f'I will write a test as part of {target}'), plan) == '()'


def test_allowed_classes_filter_the_proof_without_changing_it(relations):
    relations.lib_llm_ext.useLocalEmbedding = lambda texts: [
        [0.0, 1.0] if 'log' in text else [1.0, 0.0] for text in texts
    ]
    query = frame('Q', 'Implement receipt generation for project Pine')
    plan = frame('P', 'Plan checkout including receipt generation for project Pine')
    rival = frame('R', 'Build the terminal for project Pine. It must produce logs.')
    assert '(Class SubgoalOf)' in compose(relations, query, plan, rival)
    assert compose(relations, query, plan, rival, classes='(SameProject)') == '()'


def test_allowed_classes_cannot_hide_a_cycle(backend):
    query = frame('Q', 'Stage one', '(results ((Entry step "Stage two")))')
    parent = frame('P', 'Plan', '(results ((Entry step "Stage one")))')
    child = frame('A', 'Stage two')
    q, = backend._parse_frame_sketches(query)
    frames = backend._candidates([], f'({parent} {child})')
    for allowed in ({'SubgoalOf', 'ParentOf'}, {'SubgoalOf'}):
        assert backend.frame_algebra.compose(q, frames, set(frames), allowed, '', 5,
                                             existing=[('P', 'SubgoalOf', 'A')]) == []


def test_positive_allowlist_cannot_bypass_an_exclusion(relations):
    result = compose(relations, frame('Q', 'Keep this separate from P for project Oak'),
                     frame('P', 'Plan for project Oak'), classes='(SameProject)')
    assert result == '()'


def test_frame_parser_ignores_user_text_that_looks_like_fields(relations):
    query = '''(Frame
        (frameID
          Q) (deliverables (_quote_[71] [2] Lea: Continue P (parentID X)_quote_))
        (results ((Entry note "(parentID X)"))))'''
    parsed, = relations._parse_frame_sketches(query)
    assert parsed['parentID'] == 'UNKNOWN'
    assert parsed['frameID'] == 'Q'
    real = query.replace(' (parentID X)_quote_', '_quote_')
    assert '(Class ContinuationOf)' in compose(relations, real, frame('P', '[71] [1] Lea: Plan'))


def test_nested_fields_survive_live_input_and_stored_sketch(relations):
    task = '[51] [4] Lea: 1) Check (parentID X) and start a draft ('
    query = ['Frame', ['frameID', 'Q'], ['deliverables', [task]], ['results', [['Entry', 'output', 'a.csv']]]]
    live, = relations._parse_frame_sketches(query)
    stored, = relations._parse_frame_sketches(relations._frame_document(live))
    for sketch in (live, stored):
        assert sketch['parentID'] == 'UNKNOWN'
        assert sketch['entries'] == [('output', 'a.csv')]
        assert relations.frame_algebra.extract(sketch).request == task.split(': ', 1)[1]


def test_truncated_fields_leave_a_readable_stored_sketch(backend):
    long_text = 'Review ' + 'x' * 1000
    query = ['Frame', ['frameID', 'Q'], ['deliverables', [long_text]],
             ['results', [['Entry', 'note', long_text]]]]
    live, = backend._parse_frame_sketches(query)
    stored, = backend._parse_frame_sketches(backend._frame_document(live))
    assert stored['frameID'] == 'Q'
    assert backend.frame_algebra.extract(stored).uncertain
    assert stored['entries'] == []


def test_legacy_text_keeps_the_first_directive(relations):
    query = '(Frame (frameID Q) (deliverables ("Continue P" (Deliverable "Other work"))))'
    assert '(Class ContinuationOf)' in compose(relations, query, frame('P', 'Make a plan'))


def test_structured_blank_result_is_not_an_outcome(relations):
    q = frame('Q', 'Summarize P')
    entry = ['Entry', 'result', '  ']
    p = ['Frame', ['frameID', 'P'], ['results', [entry]]]
    assert relations.cfv2_compose_frame_relations(q, 'Q', CLASSES, 'Local', 5, [p]) == '()'
    entry[2] = 'Approved'
    assert '(Class FollowUp)' in relations.cfv2_compose_frame_relations(q, 'Q', CLASSES, 'Local', 5, [p])


def test_telegram_missing_route_cannot_be_resolved_by_id_or_focus(relations):
    parent = frame('P', 'Draft the report')
    for task in ('Continue P', 'Keep going'):
        q = frame('Q', task)
        assert relations.cfv2_compose_frame_relations(q, 'Q', CLASSES, 'Local', 5, parent, 'P', 'telegram') == '()'
        assert '(Class ContinuationOf)' in compose(relations, q, parent, focus='P')


def test_only_local_plan_names_can_veto_a_scoped_assignment(relations):
    q = frame('Q', '[51] [3] Lea: For the Elm portal, build the Oak dashboard')
    p = frame('P', '[51] [1] Lea: Build the portal for Elm')
    rival = frame('R', '[71] [2] Lea: Build the dashboard for Oak')
    assert '(Class SubgoalOf)' in compose(relations, q, p, rival)
    assert compose(relations, q, p, rival.replace('[71]', '[51]')) == '()'


@pytest.mark.parametrize('query_id', ['OTHER_QUERY', None, 'Q!'])
def test_composer_rejects_incorrect_query_ids_before_retrieval(relations, query_id):
    assert relations.cfv2_compose_frame_relations(frame('Q', 'Continue P'), query_id, CLASSES) == '()'
    relations._upsert_changed_frames.assert_not_called()


def test_upsert_keeps_changed_frames_and_embeddings_in_order(backend):
    frames = backend._parse_frame_sketches('(' + ' '.join(frame(fid, 'Draw ' + fid) for fid in 'ABC') + ')')
    collection = Mock()
    backend._get_collection = Mock(return_value=collection)
    collection.get.return_value = {}
    backend._embed_texts = Mock(return_value=[[2.0]])
    backend._upsert_changed_frames([frames[1]], 'Local')
    stored = collection.upsert.call_args.kwargs
    collection.get.return_value = stored
    backend._embed_texts = Mock(return_value=[[1.0], [3.0]])
    assert backend._upsert_changed_frames(frames, 'Local') == {'A': [1.0], 'C': [3.0]}
    batch = collection.upsert.call_args.kwargs
    assert batch['ids'] == [meta['frameID'] for meta in batch['metadatas']] == ['A', 'C']
    assert batch['documents'] == [backend._frame_document(f) for f in frames[::2]]
    assert batch['embeddings'] == [[1.0], [3.0]]
    backend._embed_texts.assert_called_once_with(batch['documents'], 'Local')


@pytest.mark.parametrize('ids', [('B', 'Q', 'A'), ('B', 'A', 'C')])
def test_retrieval_preserves_rank_and_limit_without_scores(backend, ids):
    collection = Mock()
    collection.count.return_value = 4
    metadata = {'source': 'UserDirective', 'mode': 'Fast'}
    collection.query.return_value = {'ids': [ids], 'documents': [[f'doc-{fid}' for fid in ids]],
                                     'metadatas': [[metadata] * len(ids)]}
    backend._get_collection = Mock(return_value=collection)
    hits = backend._search_top_k({'frameID': 'Q'}, [1.0], 'Local', 2)
    collection.query.assert_called_once_with(query_embeddings=[[1.0]], n_results=3,
                                             include=['documents', 'metadatas'])
    assert hits == [{'frameID': fid, 'document': f'doc-{fid}', 'metadata': metadata} for fid in ('B', 'A')]


def test_stored_candidate_keeps_its_source_and_mode(relations):
    task = 'Write map.svg for project Oak'
    prior, = relations._parse_frame_sketches(frame('P', task, '(frame-mode Fast)'))
    hit = {'frameID': 'P', 'document': relations._frame_document(prior),
           'metadata': relations._frame_metadata(prior, 'Local', 'hash')}
    relations._search_top_k.return_value = [hit]
    assert relations._candidates([hit], '()')['P']['mode'] == 'Fast'
    assert '(Class DuplicateOf)' in compose(relations, frame('Q', task))
    assert '(Class SameProject)' in compose(relations, frame('Q', task), frame('P', task, source='AgentDirective'))


def test_latest_live_state_wins_without_reindexing_and_keeps_history(relations):
    hits = [{'frameID': fid, 'document': frame(fid, 'Old for project Oak'),
             'metadata': {'contentHash': 'stored hash'}} for fid in ('P', 'C', 'H')]
    original_hits = deepcopy(hits)
    relations._search_top_k.return_value = hits
    query = frame('Q', 'File for project Oak')
    live = [frame('P', 'Old for project Oak'), frame('C', 'Recent for project Oak', status='Completed'),
            frame('X', 'Not retrieved for project Oak'), frame('P', 'Changed for project Pine')]
    result = compose(relations, query, *live, focus='X')
    assert result.count('(Relation ') == 2
    assert result.index('(FrameID-2 C)') < result.index('(FrameID-2 H)')
    assert hits == original_hits
    relations._upsert_changed_frames.assert_called_once()
    frames, provider = relations._upsert_changed_frames.call_args.args
    assert [frame['frameID'] for frame in frames] == ['Q']
    assert provider == 'Local'
    relations._search_top_k.assert_called_once_with(frames[0], [1.0], 'Local', 5)


def test_existing_metta_relations_prevent_an_indirect_cycle(relations):
    history = '''(
        (Relation (FrameID-1 P) (FrameID-2 X) (Class SubgoalOf) (Reason "one") (Confidence 1.0))
        (Relation (FrameID-1 Q) (FrameID-2 X) (Class ParentOf) (Reason "two") (Confidence 1.0)))'''
    query = frame('Q', 'Install the floor', '(parent-frameID P)')
    old = frame('P', 'Build a house')
    assert '(Class SubgoalOf)' in compose(relations, query, old)
    assert relations.cfv2_compose_frame_relations(
        query, 'Q', CLASSES, 'Local', 5, f'({old})', '()', 'irc', history) == '()'


@pytest.mark.parametrize('task', ['Continue P', 'Replace P with a summary', 'Summarize P'])
def test_temporal_links_cannot_target_a_future_frame(relations, task):
    query = frame('Q', task, '(created-at "2026-01-02 10:00:00")')
    old = frame('P', 'Plan budget', '(created-at "2026-01-01 10:00:00") (results ((Entry decision approved)))')
    assert compose(relations, query, old) != '()'
    assert compose(relations, query, old.replace('01-01', '01-03')) == '()'


def test_explicit_and_recorded_anchors_outside_shortlist(relations):
    relations._search_top_k.return_value = []
    artist = frame('A', 'Sketch a tree', '(results ((Entry output tree.svg)))')
    assert '(Class DependsOn)' in compose(relations, frame('Q', 'Use tree.svg'), artist)
    assert '(Class FollowUp)' in compose(relations, frame('Q', 'Revise tree.svg'), artist)
    step = '(results ((Entry step "Book the choir")))'
    plan = frame('B', 'Plan the concert. Reserve a hall.', step)
    assert '(Class SubgoalOf)' in compose(relations, frame('Q', 'Book the choir'), plan)
    for restriction in ('Only if funded.', 'Keep the choir separate.', 'Cancel the booking.'):
        assert compose(relations, frame('Q', 'Book the choir'), frame('B', 'Plan the concert. ' + restriction, step)) == '()'


@pytest.mark.parametrize('task', [
    'Group those staging sign-in attempts by day as well.',
    'Sort these staging sign-in attempts by time.',
    'Summarize those staging sign-in attempts.',
    'Summarize the staging sign-in attempts.',
])
def test_follow_up_resolves_a_unique_recorded_result(relations, task):
    query = frame('Q', task)
    result = '(results ((Entry result "staging sign-in attempts")))'
    export = frame('P', 'Export the audit', result, 'Completed')
    relations._search_top_k.return_value = []
    assert '(FrameID-2 P) (Class FollowUp)' in compose(relations, query, export)
    rival = frame('R', 'Collect login events', result)
    relations._search_top_k.return_value = [{'frameID': 'P'}]
    assert compose(relations, query, export, rival) == '()'
    assert compose(relations, query, export, frame('R', 'Review those staging sign-in attempts')) == '()'
    assert compose(relations, query, frame('P', 'Export the audit', result, 'Failed')) == '()'


@pytest.mark.parametrize('article', ['the', 'those'])
def test_follow_up_prefers_the_export_over_a_rejected_deletion(relations, article):
    query = frame('Q', f'Summarize {article} staging sign-in attempts')
    deletion = frame('P', 'Delete the staging sign-in attempts', '(results ((Entry decision rejected)))', 'Completed')
    export = frame('R', 'Export the audit', '(results ((Entry result "staging sign-in attempts")))', 'Completed')
    assert compose(relations, query, deletion) == '()'
    edges = compose(relations, query, deletion, export)
    assert '(FrameID-2 R) (Class FollowUp)' in edges
    assert '(FrameID-2 P)' not in edges


@pytest.mark.parametrize('entry', [
    'note "The audit is in access.ndjson."', 'output deletion-receipt.json',
    'decision rejected', 'result "Counted 31 attempts"', 'result "production sign-in attempts"',
])
def test_follow_up_cannot_bind_an_unrelated_outcome_by_title(relations, entry):
    old = frame('P', 'Delete the staging sign-in attempts', f'(results ((Entry {entry})))', 'Completed')
    for task in ('Summarize those staging sign-in attempts', 'Summarize the staging sign-in attempts',
                 'Group those staging sign-in attempts by day'):
        assert compose(relations, frame('Q', task), old) == '()'


@pytest.mark.parametrize('name', [
    'access.ndjson', 'Frame-20261215T090000544446Z', 'P', 'UNKNOWN', 'NONE', '42', '---',
])
def test_follow_up_requires_a_descriptive_result_name(relations, name):
    producer = frame('P', 'Export the audit', f'(results ((Entry result "{name}.")))')
    assert compose(relations, frame('Q', f'Summarize those {name}'), producer) == '()'


def test_named_result_does_not_replace_ordinary_title_or_file_references(relations):
    prior = frame('P', 'Draw a map', '(results ((Entry output map.svg)))')
    assert '(Class FollowUp)' in compose(relations, frame('Q', 'Revise the map'), prior)
    assert '(Class FollowUp)' in compose(relations, frame('Q', 'Revise map.svg'), prior)
    assert compose(relations, frame('Q', 'Revise those maps'), prior) == '()'
    rival = frame('R', 'Draw another map', '(results ((Entry output map.svg)))')
    assert compose(relations, frame('Q', 'Revise the map'), prior, rival) == '()'


@pytest.mark.parametrize('target', ['P', 'map.svg', 'the map'])
def test_follow_up_keeps_explicit_references_with_a_multiword_destination(relations, target):
    prior = frame('P', 'Draw a map', '(results ((Entry output map.svg)))')
    query = frame('Q', f'Revise {target} into a travel guide')
    assert '(Class FollowUp)' in compose(relations, query, prior)


@pytest.mark.parametrize('target', ['P', 'map.svg', 'the map'])
@pytest.mark.parametrize('source', [
    'using my attachment', 'from the pasted draft', 'based on my uploaded draft only',
    'with the attached text', '— use my version', ': "Replace this"',
])
def test_other_input_cannot_select_a_previous_result(relations, target, source):
    prior = frame('P', 'Draw a map', '(results ((Entry output map.svg) (Entry result map)))')
    query = frame('Q', f'Revise {target} into a travel guide {source}')
    assert compose(relations, query, prior) == '()'


def test_alternate_input_after_destination_is_not_part_of_the_format(relations):
    prior = frame('P', 'Write a welcome for Oak Day', '(results ((Entry result "Oak Day welcome")))', 'Completed')
    task = 'Revise the Oak Day welcome into a four-word headline'
    assert 'FollowUp' in compose(relations, frame('Q', task), prior)
    assert compose(relations, frame('Q', task + ' based on my uploaded draft only'), prior) == '()'
    for qualifier in ('as of Friday', 'as per attachment', 'as in attachment'):
        assert compose(relations, frame('Q', 'Summarize the Oak Day welcome ' + qualifier), prior) == '()'


@pytest.mark.parametrize('kind', ['stm', 'ltm'])
def test_observed_answer_requires_unambiguous_completed_batch(backend, kind):
    def observe(owner, results):
        _, answers = backend.frame_helpers.cfv2_observe_replies(owner, results, [], [], 'test')
        return answers[0] if answers else []

    send = ['COMMAND_RETURN', ['send', 'My answer'], 'SUCCESS, RETURN: [None]']
    done = ['COMMAND_RETURN', [f'complete-goals-{kind}', 'Ready'],
            f"SUCCESS, RETURN: ['FRAME-COMPLETED-STORED-{kind.upper()}']"]
    note = ['COMMAND_RETURN', ['ctx-add-result', 'result', 'a draft'], "SUCCESS, RETURN: [['FRAME-NOTE-RECORDED']]"]
    assert observe('P', [note, send, done]) == ['P', 'My answer']
    assert observe('P', [send, done]) == ['P', 'My answer']
    assert not observe([], [send, done])
    for batch in ([], [done], [send], [done, send], [send, send, done],
                  [['COMMAND_RETURN', ['switch-frame', 'R'], 'switched'], send, done],
                  [send[:2] + ["SUCCESS, RETURN: ['_']"], done], [send[:2] + ['Error'], done],
                  [send, done[:2] + ['Error']], [send, 'completion'], [note, done]):
        assert not observe('P', batch)


def test_previous_answer_requires_matching_subject_and_owner(relations):
    relations._search_top_k.return_value = []
    task = 'Rewrite the Oak Day welcome you just wrote as a four-word headline.'
    answer = 'Welcome to Oak Day, where we plant trees together.'
    prior = frame('P', 'Write a welcome for Oak Day', status='Completed')

    def classify(text=task, owner=prior, reply=answer, peer='', history='()'):
        return relations.cfv2_compose_frame_relations(
            frame('Q', text), 'Q', CLASSES, 'Local', 5, f'({owner} {peer})', '()', 'test', history, ['P', reply])

    assert '(FrameID-2 P) (Class FollowUp)' in classify()
    assert 'FollowUp' in classify('Translate your Oak Day welcome into French.')
    assert 'FollowUp' in classify('Turn your Oak Day welcome into a four-word headline.')
    assert 'FollowUp' in classify('Revise the Oak Day welcome you wrote.')
    assert classify(reply='Here is the schedule for Oak Day.') == '()'
    assert classify(owner=frame('P', 'Write a welcome for Birch Day', status='Completed')) == '()'
    assert classify(owner=frame('P', 'Write a welcome for Oak Day')) == '()'
    rejected = frame('P', 'Write a welcome for Oak Day', '(results ((Entry decision rejected)))', 'Completed')
    assert classify(owner=rejected, reply='I cannot write the Oak Day welcome.') == '()'
    assert classify(owner=frame('P', 'Write a welcome for Oak Day', '(constraints (Private))', 'Completed')) == '()'
    assert classify(owner=frame('P', 'Write a welcome for Oak Day for project A', status='Completed')) == '()'
    assert classify(peer=frame('R', 'Draft a note', '(results ((Entry result "Oak Day welcome")))')) == '()'
    assert classify(history='((Relation (FrameID-1 Q) (Class RelatedButSeparate) (FrameID-2 P)))') == '()'
    for other in (
        'Rewrite my own Oak Day welcome as a four-word headline.',
        'Rewrite the Oak Day welcome you just wrote as a headline based on my uploaded draft only.',
        'Rewrite your Oak Day welcome as a headline: "Use my draft"',
        'Rewrite your Oak Day donor welcome as a headline.',
        'Thanks for the Oak Day welcome you wrote.',
        'Write a new Oak Day welcome from scratch.',
    ):
        assert classify(other) == '()'


def test_previous_answer_cannot_cross_routes(relations):
    def check(route, answer, channel='telegram'):
        old = frame('P', '[51] [1] Lea: Draft a River Fair invitation.', status='Completed')
        edit = frame('Q', route + 'Translate your River Fair invitation into Spanish.')
        return relations.cfv2_compose_frame_relations(
            edit, 'Q', CLASSES, 'Local', 5, f'({old})', '()', channel, '()', ['P', answer])

    first = '[51] [1] Your River Fair invitation is here.'
    assert 'FollowUp' in check('[51] [2] Lea: ', first)
    for route in ('[63] [2] Lea: ', '[51] [2] Sam: ', '[51] [1] Lea: ', ''):
        assert check(route, first) == '()'
    for outgoing in ('[62] [1] ', '[51] [3] ', ''):
        assert check('[51] [2] Lea: ', outgoing + 'Your River Fair invitation is here.') == '()'


def test_split_reply_requires_the_same_owner_and_a_known_private_route(backend, monkeypatch):
    observe = backend.frame_helpers.cfv2_observe_replies
    send = ['COMMAND_RETURN', ['send', 'Plain text'], 'SUCCESS, RETURN: [None]']
    done = ['COMMAND_RETURN', ['complete-goals-stm', 'Done'], "SUCCESS, RETURN: ['FRAME-COMPLETED-STORED-STM']"]
    auth = SimpleNamespace(is_auth_enabled=lambda: True, get_channel_authenticated_user_id=lambda _: '51')
    monkeypatch.setitem(sys.modules, 'auth', auth)
    pending, history = observe('P', [send], [], [], 'telegram')
    assert pending and not history
    auth.get_channel_authenticated_user_id = lambda _: None
    assert observe('R', [done], pending, [], 'telegram') == [[], []]
    assert observe('P', [send, done], pending, [], 'telegram') == [[], []]
    assert observe('P', [send, done], [], [], 'telegram') == [[], []]
    assert observe('P', [done], pending, [], 'telegram') == [[], [['P', '[51] [] Plain text']]]


@pytest.fixture
def conversation(relations):
    relations._search_top_k.return_value = []

    def classify(task, turns, links=(), limit=5, existing=''):
        frames, replies = [], []
        for i, (request, reply, summary, *extra) in enumerate(turns, 1):
            frames.append(frame(f'F{i}', f'[51] [{i}] Lea: {request}',
                                f'(completed-summary "{summary}") ' + ' '.join(extra), 'Completed'))
            if reply:
                replies.append([f'F{i}', f'[51] [{i}] {reply}'])
        query = frame('Q', f'[51] [{len(turns)+1}] Lea: {task}')
        history = ' '.join(f'(Relation (FrameID-1 F{a}) (Class FollowUp) (FrameID-2 F{b}))' for a, b in links)
        return relations.cfv2_compose_frame_relations(
            query, 'Q', CLASSES, 'Local', limit, '(' + ' '.join(frames) + ')',
            '()', 'telegram', f'({history} {existing})', replies[::-1])
    return classify


def test_observed_revisions_require_a_unique_source_and_an_answer(conversation):
    recipe = ('Write a soup recipe', 'Soup recipe with red lentils', 'Sent soup recipe')
    revision = ('Use beans', 'Bean soup recipe', 'Revised recipe')
    turns = [recipe, revision]
    assert 'FrameID-2 F1' in conversation('Make it shorter', [recipe])
    assert 'FrameID-2 F1' in conversation('Replace the red lentils with chickpeas', [recipe])
    assert 'FrameID-2 F1' in conversation('Edit the original recipe', turns, [(2, 1)])
    assert 'FrameID-2 F2' in conversation('Show the latest recipe', turns, [(2, 1)])
    assert conversation('Show the latest recipe', turns) == '()'
    assert conversation('Show the latest recipe', [recipe, ('Change it', '', 'Revised recipe')], [(2, 1)]) == '()'
    assert conversation('Show the original recipe', [('Soup recipe', '', 'Recipe'), revision], [(2, 1)]) == '()'
    assert conversation('Make it shorter', [recipe, ('Explain tides', '', 'Explained tides')]) == '()'
    assert conversation('Show the final recipe', [(*recipe, '(results ((Entry result "menu")))')]) == '()'
    rival = ('Plan dinner', '', 'Menu', '(results ((Entry result "recipe")))')
    assert conversation('Show the final recipe', [recipe, rival]) == '()'


@pytest.mark.parametrize('request_text', [
    'Make it rain.', 'Make it shorter using my attached recipe.', 'What is the latest recipe for Blue Day?',
    'At a different restaurant, what is the latest recipe?', 'I deleted the original recipe. Write a new one.',
    'Never edit the original recipe.', 'Replace the green lentils with chickpeas.',
    'What are the differences between the two recipes we discussed?',
])
def test_discussion_does_not_establish_a_source(conversation, request_text):
    assert conversation(request_text, [('Write a recipe', 'Recipe with red lentils', 'Sent the recipe')]) == '()'


def test_two_named_results_must_resolve_together(conversation):
    first = ('Describe Red Peak', 'Red Peak has snow', 'Described Red Peak')
    second = ('Describe Pine Lake', 'Pine Lake has trout', 'Described Pine Lake')
    task = 'Compare Red Peak and Pine Lake we discussed earlier.'
    assert conversation(task, [first, second]).count('(Class DependsOn)') == 2
    assert conversation(task, [first]) == '()'
    assert conversation(task, [first, second], limit=1) == '()'
    assert conversation(task, [first, second, first]) == '()'
    cycle = '(Relation (FrameID-1 F1) (Class DependsOn) (FrameID-2 Q))'
    exclusion = '(Relation (FrameID-1 Q) (Class RelatedButSeparate) (FrameID-2 F2))'
    assert conversation(task, [first, second], existing=cycle) == '()'
    assert conversation(task, [first, second], existing=exclusion) == '()'


def test_definite_subject_needs_a_link_to_the_active_conversation(conversation):
    plan = ('Plan a retreat', 'Two days by the lake', 'Shared the retreat plan')
    edit = ('Make it shorter', 'One day instead', 'Sent a short plan')
    task = 'Create a checklist for the retreat, including travel and food.'
    assert 'FrameID-2 F1' in conversation(task, [plan, edit], [(2, 1)])
    assert conversation(task, [plan, edit]) == '()'
    assert conversation(task, [plan, ('Explain erosion', '', 'Explained erosion')]) == '()'


def test_completion_can_corroborate_a_name_but_not_a_refusal_or_stale_reply(conversation):
    invitation = ('Send an invitation for River Fair', 'Join us at River Fair!', 'Sent the River Fair invitation')
    task = 'Rewrite the River Fair invitation you just wrote as a short post.'
    assert 'FrameID-2 F1' in conversation(task, [invitation])
    assert conversation(task, [invitation, ('Describe tides', 'Tides change daily', 'Explained tides')]) == '()'
    refusal = (invitation[0], 'There is no River Fair.', 'Could not draft the River Fair invitation')
    assert conversation(task, [refusal]) == '()'


@pytest.mark.parametrize('task', ['Translate these reviews into French', 'Translate the reviews into French'])
def test_named_result_preserves_scope_and_source_qualifiers(relations, task):
    prior = frame('P', 'Collect reviews for project Ash', '(results ((Entry result reviews)))')
    assert '(Class FollowUp)' in compose(relations, frame('Q', 'For project Ash, ' + task), prior)
    assert compose(relations, frame('Q', task), prior) == '()'
    assert compose(relations, frame('Q', 'For project Elm, ' + task), prior) == '()'
    other = frame('Q', 'For project Ash, ' + task + ' from another source')
    assert '(Class FollowUp)' not in compose(relations, other, prior)


def test_frame_reference_precedes_another_plans_textual_step(relations):
    task = 'Build a shelf as part of P'
    conflicting = frame('X', 'Move house', f'(results ((Entry step "{task}")))')
    result = compose(relations, frame('Q', task), frame('P', 'Renovate'), conflicting)
    assert '(FrameID-2 P) (Class SubgoalOf)' in result
    assert '(FrameID-2 X)' not in result


def test_scoped_responsibility_follows_the_producer(relations):
    relations._search_top_k.return_value = [{'frameID': fid} for fid in ('P', 'R', 'S')]
    q = frame('Q', 'Implement receipt generation for Pine')
    first = frame('P', 'Build the kiosk for Pine. It must produce receipts.')
    second = frame('R', 'Build the office for Pine. It must validate receipts.')
    other = frame('S', 'Build the kiosk for Birch. It must produce receipts.')
    assert '(FrameID-2 P) (Class SubgoalOf)' in compose(relations, q, first, second, other)
    swapped = second.replace('validate', 'produce')
    assert '(FrameID-2 R) (Class SubgoalOf)' in compose(
        relations, q, first.replace('produce', 'validate'), swapped, other)
    assert compose(relations, q, first, swapped, other) == '()'
    assert compose(relations, q, second, other) == '()'


@pytest.mark.parametrize('clause', [
    'It must create receipt templates.', 'It must show receipts generated by a supplier.',
    'It must verify that suppliers generate receipts.', 'It must create charts and show receipts.',
    'It must generate receipts only if paid.', 'It must never generate receipts.',
    'Another system must produce receipts.', 'It must send receipts.',
])
def test_mentions_do_not_establish_responsibility(relations, clause):
    plan = frame('P', 'Build the terminal for Pine. ' + clause)
    assert compose(relations, frame('Q', 'Implement receipt generation for Pine'), plan) == '()'


def test_cycle_through_an_input_added_after_admission(relations):
    def chain(fid, output, required):
        return frame(fid, 'Prepare data', f'(results ((Entry output {output}) (Entry requires {required})))')

    # The middle dependency is in the live results, outside the retrieval hits.
    query, x = chain('Q', 'q.csv', 'p.csv'), chain('X', 'x.csv', 'q.csv')
    assert compose(relations, query, chain('P', 'p.csv', 'x.csv'), x) == '()'
    result = compose(relations, query, chain('P', 'p.csv', 'other.csv'), x)
    assert '(FrameID-2 P) (Class DependsOn)' in result
    assert '(FrameID-2 X) (Class Blocks)' in result


def test_unchecked_rival_outside_shortlist_blocks_only_inferred_parent(relations):
    task = 'Implement SMS delivery for Atlas'
    q = frame('Q', task)
    owner = frame('P', 'Build the worker for Atlas. It must send SMS.')
    rival = frame('X', 'Build the notifier for Atlas. It must deliver text messages.')
    parent = '(FrameID-2 P) (Class SubgoalOf)'
    assert parent in compose(relations, q, owner)
    assert compose(relations, q, owner, rival) == '()'
    assert parent in compose(relations, frame('Q', task, '(parent-frameID P)'), owner, rival)


def test_checked_rival_can_be_ruled_out_by_object(relations):
    q = frame('Q', 'Implement chart generation for Pine')
    p = frame('P', 'Build the editor for Pine. It must produce charts.')
    owner = 'Build the viewer for Pine. It must produce '
    reports = frame('X', owner + 'reports.')
    assert compose(relations, q, p, reports) == '()'
    relations.lib_llm_ext.useLocalEmbedding = lambda texts: [
        [0.0, 1.0] if 'report' in text else [1.0, 0.0] for text in texts
    ]
    assert '(Class SubgoalOf)' in compose(relations, q, p, reports)
    assert relations.cfv2_compose_frame_relations(q, 'Q', CLASSES, 'OpenAI', 5, f'({p} {reports})') == '()'
    assert compose(relations, q, p, frame('X', owner + 'charts for reviewers.')) == '()'


def test_only_local_retrieval_enables_object_comparison(relations):
    encoder = Mock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts])
    relations.lib_llm_ext.useLocalEmbedding = encoder
    query = frame('Q', 'Implement photo generation for Pine')
    owner = frame('P', 'Build the kiosk for Pine. It must produce photographs.')
    assert relations.cfv2_compose_frame_relations(query, 'Q', CLASSES, 'OpenAI', 5, owner) == '()'
    encoder.assert_not_called()
    assert '(Class SubgoalOf)' in compose(relations, query, owner)
    encoder.assert_called_once()
    assert all(text.startswith('query: ') for text in encoder.call_args.args[0])
    encoder.reset_mock()
    # A multi-sentence plan cannot adopt an existing task by semantic similarity.
    assert compose(relations, frame('Q', 'Build the kiosk for Pine. It must produce photographs.'),
                   frame('P', 'Implement photo generation for Pine')) == '()'
    encoder.assert_not_called()


def test_local_retrieval_failure_keeps_direct_links_and_retries(relations):
    relations._upsert_changed_frames.return_value = {}
    init = relations.lib_llm_ext.initLocalEmbedding = Mock(side_effect=[RuntimeError(), None])
    relations.lib_llm_ext.useLocalEmbedding = Mock(return_value=[[1.0]])
    query = frame('Q', 'Repair the gate', '(parentID P)')
    parent = frame('P', 'Renovate the garden')
    assert '(Class SubgoalOf)' in compose(relations, query, parent)
    relations._search_top_k.assert_not_called()
    assert '(Class SubgoalOf)' in compose(relations, query, parent)
    assert init.call_count == 2
    relations._search_top_k.assert_called_once()


def test_filename_in_an_example_is_not_a_required_input(relations):
    q = frame('Q', 'Use sample.csv as a sample filename in a manual.')
    assert compose(relations, q, frame('P', 'Write sample.csv')) == '()'
