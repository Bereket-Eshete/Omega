import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import providers

FRAME_TOOLS = {
    'new-frame', 'new-autonomous-frame', 'switch-mode', 'switch-frame',
    'send_probe', 'show-root-frame', 'show-current-frame', 'show-frame-index',
    'show-active-framespace', 'show-completed-framespace', 'show-frame-relation',
    'ctx-add-hypothesis', 'ctx-add-result', 'complete-goals-stm',
    'complete-goals-ltm', 'clear-frame-junk',
}


def prepare_prompt_renderer():
    """Let lib_llm initialize without real credentials; tests make no API calls."""
    os.environ.setdefault('OPENAI_API_KEY', 'context-plugin-test')


def block_frame_backend_import():
    """Simulate an unavailable backend for the startup-failure test."""
    sys.modules['frame_relation'] = None


def unblock_frame_backend_import():
    sys.modules.pop('frame_relation', None)


def offline_frame_search(candidate=None):
    """Run the real composer against the live session without an embedding service."""
    import frame_relation
    stub = patch.multiple(
        frame_relation,
        _upsert_changed_frames=lambda frames, provider: {f['frameID']: [1.0] for f in frames},
        _search_top_k=lambda *args: [{'frameID': candidate}] if candidate else [],
    )
    stub.start()
    return stub


def composition_cases():
    path = Path(__file__).parents[1] / 'res/frame_composition_eval.json'
    return [[c['id'], c['candidate'], c.get('rival', []), c.get('entry', []), c['query'],
             c['relation'] or 'Unknown', c['prompt']] for c in json.loads(path.read_text(encoding='utf-8'))]


def composition_outcome(candidate, rival, query, focus, active, edges, prompt, relation, level):
    """Compare actual admission and projection to the labeled case, including extra links."""
    frames = [dict(f[1:]) for f in active if f]
    ids = [f['frameID'] for f in frames]
    expected = [candidate, query] + ([rival] if rival else [])
    if focus != candidate or len(set(ids)) != len(expected) or sorted(ids) != sorted(expected):
        return 'Admission changed focus or reused a frame'
    if any(f['parent-frameID'] or f['status'] != 'Active' for f in frames):
        return 'Admission changed hierarchy or status'
    links = [dict(edge[1:]) for edge in edges]
    actual = [(e['FrameID-1'], e['Class'], e['FrameID-2']) for e in links]
    wanted = [] if relation in ('Unknown', 'Unrelated') else [(query, relation, candidate)]
    if actual != wanted:
        return f'Expected {wanted}, got {actual}'
    if level == 'Excluded':
        return not prompt
    if len(prompt) != 1 or prompt[0][1] != ['relations', [relation]]:
        return 'Incorrect related frames in prompt'
    content = dict(prompt[0][2][1:])
    return (content['frameID'] == candidate and content['context-level'] == level
            and bool(content['history-summary']) == (relation != 'Supersedes'))


def telegram_message(chat_id, message_id, text):
    """Return the same bare Python string as the Telegram receiver."""
    return f'[{chat_id}] [{message_id}] {text}'


def result_call(tools):
    request = providers.LLMRequest().with_tools(tools)
    response = providers.LLMResponse().add_tool_call(
        providers.LLMToolCall().with_name('ctx-add-result').with_id('frame-result-1')
        .with_arguments({'variant': 'checked', 'metrics': 'frame tool result'}))
    response = providers._validate_response(request, response)
    assert not response.is_error()
    assert not response.calls[0].is_error()
    return providers.llmResponseToSExpr(response)


def has_completion_tool(tools):
    matches = [tool for tool in tools if tool.name == 'complete-goals-stm']
    return len(matches) == 1 and [p.name for p in matches[0].parameters] == ['summary']


def has_all_frame_tools(tools):
    return FRAME_TOOLS <= {tool.name for tool in tools}


def is_frame_tool(name):
    """Check whether a registered skill belongs to the context plugin."""
    return name in FRAME_TOOLS


def has_no_frame_tools(tools):
    return FRAME_TOOLS.isdisjoint(tool.name for tool in tools)
