"""Object equivalence can support a unique parent or disqualify a competing one."""
from math import sqrt
from pathlib import Path
from unittest.mock import Mock

import pytest


def vectors(similarities):
    # Each requested form is [1, 0]. Give its counterpart the desired cosine.
    def embed(texts):
        scores = (similarities.get(text, 1.0) for text in texts)
        return [[s, sqrt(1 - s * s)] for s in scores]

    return Mock(side_effect=embed)


@pytest.fixture
def embed():
    return vectors({
        'query: thumbnail image': .955,
        'query: The requested output is thumbnail image.': .990,
        'query: image': .876,
        'query: thumbnail URL': .934,
        'query: The requested output is thumbnail URL.': .981,
        'query: URL': .857,
    })


def frame(fid, text):
    return dict(frameID=fid, parentID='UNKNOWN', status='Active', deliverable=text)


@pytest.fixture(autouse=True)
def plugin_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def parents():
    from plugins.context import frame_algebra as alg

    def run(*claims, task='thumbnail generation', scope='Cedar', embed=None, retrieved=None):
        query = frame('Q', f'Implement {task} for {scope}.')
        frames = {fid: frame(fid, f'Build the {fid} module for Cedar. It must {claim}.')
                  for fid, claim in zip('ABC', claims)}
        edges = alg.compose(query, frames, set(frames) if retrieved is None else retrieved,
                            {'SubgoalOf'}, '', 5, embed_objects=embed)
        return {edge['frameID2'] for edge in edges}

    return run


def test_literal_match_survives_without_embeddings(parents):
    assert parents('create thumbnails') == {'A'}
    assert parents('create thumbnail images') == set()


def test_unique_producer_uses_one_deduplicated_batch(parents, embed):
    assert parents('display thumbnails', 'create thumbnail images', embed=embed) == {'B'}
    embed.assert_called_once()
    texts, = embed.call_args.args
    assert len(texts) == len(set(texts))
    assert set(texts) == {
        'query: thumbnail', 'query: thumbnail image', 'query: image',
        'query: The requested output is thumbnail.',
        'query: The requested output is thumbnail image.',
    }


def test_similarity_cannot_override_scope_or_action(parents, embed):
    assert parents('create thumbnail images', scope='Pine', embed=embed) == set()
    assert parents('display thumbnail images', embed=embed) == set()
    assert parents('create thumbnails', embed=embed) == {'A'}
    embed.assert_not_called()


def test_numeric_qualifiers_survive_an_apparent_match(parents):
    assert parents('create version-2 reports', task='version-1 report generation',
                   embed=vectors({})) == set()


def test_incomplete_comparison_cannot_choose_between_rivals(parents):
    embed = Mock(side_effect=RuntimeError('unavailable'))
    assert parents('create thumbnails', 'generate thumbnail images', embed=embed) == set()
    embed.assert_called_once()


def test_oversized_comparison_withholds_instead_of_truncating():
    from plugins.context import frame_objects

    embed = vectors({})
    pairs = {('photo', f'picture {i}') for i in range(40)}
    assert frame_objects.compare(pairs, embed) == (set(), pairs)
    embed.assert_not_called()


def test_abbreviation_matches_a_sender_only(parents):
    embed = vectors({
        'query: text message': .904,
        'query: The requested output is text message.': .958,
        'query: message': .888,
    })
    assert parents('send text messages', 'receive SMS', task='SMS delivery', embed=embed) == {'A'}


def test_coincidental_initials_cannot_establish_ownership(parents):
    assert parents('send signed monthly statements', task='SMS delivery') == set()
    assert parents('send signed monthly statements', task='SMS delivery', embed=vectors({})) == set()
    assert parents('send SMS', task='SMS delivery') == {'A'}


@pytest.mark.parametrize('first, second', [
    ('create thumbnail images', 'generate thumbnails'),
    ('create thumbnails', 'generate thumbnail images'),
    ('create thumbnails', 'generate thumbnail images for guest uploads'),
    ('create thumbnail images', 'generate thumbnail images'),
])
def test_second_owner_outside_shortlist_blocks_a_choice(parents, embed, first, second):
    assert parents(first, second, embed=embed, retrieved={'A'}) == set()


def test_related_object_can_veto_but_cannot_authorize_a_link(parents, embed):
    assert parents('generate thumbnail URLs', embed=embed) == set()
    assert parents('generate thumbnail URLs', 'create thumbnail images', embed=embed) == set()
    assert parents('create thumbnail images for guest uploads', embed=embed) == set()


def test_spacing_alone_can_only_veto(parents):
    embed = vectors({'query: payslip': .75, 'query: The requested output is payslip.': .8})
    assert parents('create payslips', task='pay slip generation', embed=embed) == set()
    assert parents('create pay slips', 'generate payslips', task='pay slip generation', embed=embed) == set()
    assert parents('create pay slips', task='PAYSLIP generation', embed=vectors({})) == set()


@pytest.mark.parametrize('changed_word, expected', [(.97, {'A'}), (.78, set())])
def test_shared_noun_requires_support_for_the_changed_modifier(parents, changed_word, expected):
    embed = vectors({
        'query: mathematics worksheet': .98,
        'query: The requested output is mathematics worksheet.': .99,
        'query: mathematics': changed_word,
    })
    assert parents('create mathematics worksheets', task='math worksheet generation', embed=embed) == expected


@pytest.mark.parametrize('result', [
    lambda texts: [],
    lambda texts: [[0.0, 0.0] for _ in texts],
    lambda texts: [[float('nan'), 1.0] for _ in texts],
    lambda texts: [[1.0] if i else [1.0, 0.0] for i in range(len(texts))],
    RuntimeError('encoder unavailable'),
])
def test_failed_or_invalid_batch_never_establishes_a_parent(parents, result):
    assert parents('create thumbnail images', embed=Mock(side_effect=result)) == set()
