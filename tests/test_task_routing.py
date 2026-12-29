"""Use the real provider validator with synthetic routing decisions."""

import json
from pathlib import Path
from unittest.mock import DEFAULT, Mock

import pytest

import channels
import providers


@pytest.fixture
def router(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins/context"))
    from task_routing import TaskRouter

    monkeypatch.setattr(channels, "_commchannel", Mock())
    monkeypatch.setattr(providers, "_llmprovider", Mock())
    return TaskRouter()


def route(router, calls, message="Update", frames=()):
    response = providers.LLMResponse()
    for name, args in calls:
        response.add_tool_call(providers.LLMToolCall().with_name(name).with_arguments(args))
    providers._llmprovider.chat.return_value = response
    return router.route(message, frames, 100, "medium")


def test_ids_distinguish_open_tasks_with_the_same_title(router):
    router.attach("first", "Trip planning")
    router.attach("second", "Trip planning")
    router.attach("gone", "Outdated title")
    frames = [("first", "Blocked"), ("second", "Suspended")]
    assert route(router, [("reuse", {"id": "2"})], frames=frames) == ["reuse", "first", "Update"]
    request = providers._llmprovider.chat.call_args.args[0]
    assert len(request.messages) == 2
    assert json.loads(request.messages[1].content)["open_tasks_latest_first"] == [
        {"id": "1", "title": "Trip planning", "status": "Suspended"},
        {"id": "2", "title": "Trip planning", "status": "Blocked"},
    ]


def test_retirement_waits_for_the_frame_to_be_stored(router):
    router.limit = 1
    router.attach("review", "Review")
    assert router.release("review", "LTM") == []
    router.attach("trip", "Trip")
    assert router.release("trip", "STM") == ["review"]
    assert "review" in router.tasks
    router.finish("review")
    assert list(router.tasks) == ["trip"]


def test_running_blocked_and_deliberately_paused_tasks_survive_pressure(router):
    router.limit = 2
    router.attach("report", "Report")
    router.release("report", "STM")
    router.attach("report", "")  # Active again, the previous answer is stale.
    router.attach("waiting", "Awaiting approval")
    router.release("waiting", "Blocked")
    router.attach("paused", "Paused work")
    assert router.release("paused", "Suspended") == []
    assert router.release("report", "STM") == ["report"]


def test_retry_recovers_without_asking_the_user(router):
    chat = providers._llmprovider.chat
    chat.side_effect = [providers.LLMResponse().with_error("Unavailable"), DEFAULT]
    assert route(router, [("create", {"title": "Trip"})]) == ["create", "Trip", "Update"]
    assert chat.call_count == 2
    assert not router.pending


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [("send", {"content": "unexpected"})],
        [("create", {"title": "   "})],
        [("create", {"title": "one\ntwo"})],
        [("create", {"title": "a" * 161})],
        [("reuse", {"id": "not-listed"})],
        [("reuse", {"id": "1", "extra": "field"})],
        [("reuse", {})],
        [("reuse", {"id": "1"}), ("create", {"title": "Another task"})],
    ],
)
def test_invalid_decision_never_selects_or_changes_a_task(router, calls):
    router.attach("existing", "Weekly report")
    before = router.tasks.copy()
    action, question, _ = route(router, calls, frames=[("existing", "Active")])
    assert providers._llmprovider.chat.call_count == 2
    assert action == "clarify" and router.pending == ["Update", question]
    assert router.tasks == before


def test_clarification_cannot_leak_into_an_independent_request(router):
    route(router, [("clarify", {"question": "Which file?"})], "Remove that file")
    result = route(
        router, [("create", {"title": "Price estimate", "resolves": "no"})], "Get a quote"
    )
    assert result == ["create", "Price estimate", "Get a quote"]
    assert not router.pending


@pytest.mark.parametrize(
    "message, title, resolves",
    [("The engineering meeting", "Meeting", "yes"), ("Calculate book tax", "Tax", "no")],
)
def test_resend_after_invalid_routes_preserves_the_pending_question(router, message, title, resolves):
    route(router, [("clarify", {"question": "Which meeting?"})], "Reschedule it to 4 PM")
    assert router.inform("Which meeting?")
    action, notice, _ = route(router, [("reuse", {"id": "99", "resolves": "yes"})], message)
    assert action == "clarify" and "send it again" in notice
    assert router.inform(notice)
    assert router.pending == ["Reschedule it to 4 PM", "Which meeting?"]

    result = route(router, [("create", {"title": title, "resolves": resolves})], message)
    if resolves == "yes":
        assert json.loads(result[2]) == {
            "previous_request": "Reschedule it to 4 PM",
            "clarification": "Which meeting?",
            "current_message": message,
        }
    else:
        assert result == ["create", title, message]
    assert not router.pending


def test_multiple_clarifications_preserve_the_original_request(router):
    route(router, [("clarify", {"question": "Which file?"})], "Review it")
    assert router.inform("Which file?")
    route(router, [("clarify", {"question": "Which section?", "resolves": "yes"})], "notes.md")
    assert router.inform("Which section?")
    providers._llmprovider.chat.side_effect = [providers.LLMResponse().with_error("Unavailable"), DEFAULT]
    result = route(router, [("create", {"title": "Review", "resolves": "yes"})], "Intro")
    assert json.loads(result[2]) == {
        "previous_request": "Review it",
        "clarification": "Which section?",
        "current_message": "Intro",
        "earlier_clarifications": [{"question": "Which file?", "answer": "notes.md"}],
    }
    assert not router.pending


def test_failed_clarification_does_not_leave_an_unasked_question(router):
    channels._commchannel.send.side_effect = ValueError("Destination unavailable")
    question = route(router, [("clarify", {"question": "Which file?"})])[1]
    assert not router.inform(question)
    assert not router.pending


@pytest.mark.parametrize(
    "decision",
    [
        ("reuse", {"id": "99", "resolves": "yes"}),
        ("clarify", {"question": "Which invoice?", "resolves": "no"}),
    ],
)
def test_failed_delivery_preserves_pending_clarification(router, decision):
    route(router, [("clarify", {"question": "Which project?"})], "Review")
    assert router.inform("Which project?")
    pending = router.pending.copy()
    question = route(router, [decision], "Send the invoice")[1]
    channels._commchannel.send.side_effect = ValueError("Destination unavailable")
    assert not router.inform(question)
    assert router.pending == pending
