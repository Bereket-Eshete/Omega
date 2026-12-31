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


def route(router, calls, message="Update", frames=(), retired=()):
    response = providers.LLMResponse()
    for name, args in calls:
        response.add_tool_call(providers.LLMToolCall().with_name(name).with_arguments(args))
    providers._llmprovider.chat.return_value = response
    return router.route(message, frames, 100, "medium", retired)


def test_open_tasks_and_latest_25_retired_titles_share_distinct_ids(router):
    router.attach("first", "Trip planning")
    router.attach("second", "Trip planning")
    router.attach("gone", "Outdated title")
    frames = [("first", "Blocked"), ("second", "Suspended")]
    assert route(router, [("continue_task", {"id": "2"})], frames=frames) == ["reuse", "first", "Update"]

    retired = [(f"frame-{i}", f"Task {i}") for i in range(26)]
    retired.extend([("empty", ""), ("first", "Stale title")])

    result = route(router, [("continue_task", {"id": "27"})], frames=frames, retired=retired)
    assert result == ["reopen", ["frame-1", "Task 1"], "Update"]
    payload = json.loads(providers._llmprovider.chat.call_args.args[0].messages[1].content)
    assert payload["open_tasks_latest_first"] == [
        {"id": "1", "title": "Trip planning", "status": "Suspended"},
        {"id": "2", "title": "Trip planning", "status": "Blocked"},
    ]
    assert payload["retired_tasks_latest_first"] == [
        {"id": str(choice), "title": f"Task {i}"}
        for choice, i in enumerate(range(25, 0, -1), 3)
    ]


def test_retirement_waits_for_completion_and_storage(router):
    router.limit = 2
    router.attach("report", "Report")
    router.release("report", "STM")
    router.attach("report", "")  # Active again, the previous answer is stale.
    router.attach("waiting", "Awaiting approval")
    router.release("waiting", "Blocked")
    router.attach("paused", "Paused work")
    assert router.release("paused", "Suspended") == []
    assert router.release("report", "LTM") == ["report"]
    assert router.title("report") == "Report"
    router.finish("report")
    assert set(router.tasks) == {"waiting", "paused"}


@pytest.mark.parametrize(
    "max_tokens,reasoning,expected",
    [(6000, "medium", (1024, "low")), ("512", "minimal", (512, "minimal"))],
)
def test_routing_limits_apply_to_both_attempts(router, max_tokens, reasoning, expected):
    chat = providers._llmprovider.chat
    chat.side_effect = [providers.LLMResponse(), providers.LLMResponse()]
    router.route("Plan the trip", (), max_tokens, reasoning)
    requests = [call.args[0] for call in chat.call_args_list]
    assert [(req.max_tokens, req.reasoning_mode) for req in requests] == [expected, expected]


@pytest.mark.parametrize("reason", ["timeout", "output_limit", "unavailable"])
def test_provider_failure_stops_routing_and_preserves_the_request(router, reason):
    chat = providers._llmprovider.chat
    if reason == "unavailable":
        chat.return_value = providers.LLMResponse().with_error("Internal provider details")
    else:
        call = providers.LLMToolCall().with_name("send").add_argument("content", "Worker notice")
        chat.return_value = providers.LLMResponse(provider_failure=reason).add_tool_call(call)

    action, notice, _ = router.route("Review the report", (), 6000, "medium")
    assert action == "failed" and chat.call_count == 1
    assert "Internal provider details" not in notice and "Worker notice" not in notice
    assert router.inform(notice)
    assert router.pending == ["Review the report", None]
    retry = route(router, [("create", {"title": "Review"})], "Review the report")
    assert retry == ["create", "Review", "Review the report"]
    assert json.loads(chat.call_args.args[0].messages[1].content)["pending"] is None


@pytest.mark.parametrize(
    "calls",
    [
        [("send", {"content": "unexpected"})],
        [("create", {"title": "   "})],
        [("create", {"title": "one\ntwo"})],
        [("create", {"title": "a" * 161})],
        [("continue_task", {"id": "1", "extra": "field"})],
        [("continue_task", {"id": "1"}), ("create", {"title": "Another task"})],
        [("ask_about_result", {"title": "Report date", "source_id": "1"})],
        [("ask_about_result", {"title": "Report date", "source_id": "99"})],
    ],
)
def test_invalid_decision_never_selects_or_changes_a_task(router, calls):
    router.attach("existing", "Weekly report")
    before = router.tasks.copy()
    action, _, _ = route(router, calls, frames=[("existing", "Active")], retired=[("old", "Report")])
    assert providers._llmprovider.chat.call_count == 2
    assert action == "failed" and router.pending == ["Update", None]
    assert router.tasks == before


def test_invalid_route_preserves_a_question_until_the_user_changes_topic(router):
    route(router, [("clarify", {"question": "Which meeting?"})], "Reschedule it to 4 PM")
    assert router.inform("Which meeting?")
    action, notice, _ = route(router, [("continue_task", {"id": "99", "resolves": "yes"})], "The demo")
    assert action == "failed" and "send it again" in notice
    assert router.inform(notice)
    assert router.pending == ["Reschedule it to 4 PM", "Which meeting?"]

    result = route(router, [("create", {"title": "Tax", "resolves": "no"})], "Calculate book tax")
    assert result == ["create", "Tax", "Calculate book tax"]
    assert not router.pending


def test_retry_limits_only_the_router_preview_of_a_long_exchange(router):
    export = "Check duplicate expenses.\n" + 'Taxi,"Airport",42\n' * 2000 + "Compare approved claims only."
    route(router, [("clarify", {"question": "Which month?"})], export)
    assert router.inform("Which month?")
    route(router, [("clarify", {"question": "Which team?", "resolves": "yes"})], "November")
    assert router.inform("Which team?")
    chat = providers._llmprovider.chat
    chat.side_effect = [providers.LLMResponse(), DEFAULT]
    result = route(router, [("create", {"title": "Expenses", "resolves": "yes"})], "Sales")
    preview = json.loads(chat.call_args.args[0].messages[1].content)["pending"]
    assert len(json.dumps(preview, ensure_ascii=False)) <= 4096
    assert preview[0].startswith("Check duplicate expenses.") and preview[0].endswith("approved claims only.")
    assert preview[-1] == "Which team?"
    assert json.loads(result[2]) == {
        "previous_request": export,
        "clarification": "Which team?",
        "current_message": "Sales",
        "earlier_clarifications": [{"question": "Which month?", "answer": "November"}],
    }
    assert not router.pending


def test_failed_clarification_keeps_the_request_without_the_unsent_question(router):
    channels._commchannel.send.side_effect = ValueError("Destination unavailable")
    question = route(router, [("clarify", {"question": "Which file?"})], "Review the draft")[1]
    assert not router.inform(question)
    result = route(router, [("create", {"title": "Review", "resolves": "yes"})], "notes.md")
    assert json.loads(result[2]) == {
        "previous_request": "Review the draft", "clarification": None, "current_message": "notes.md",
    }


def test_failed_followup_keeps_the_answer_once_on_resend(router):
    route(router, [("clarify", {"question": "Which file?"})], "Review the draft")
    assert router.inform("Which file?")
    route(router, [("clarify", {"question": "Which section?", "resolves": "yes"})], "notes.md")
    channels._commchannel.send.side_effect = ValueError("Destination unavailable")
    assert not router.inform("Which section?")
    assert router.pending == ["Review the draft", "Which file?", "notes.md", None]

    result = route(router, [("create", {"title": "Review", "resolves": "yes"})], "notes.md")
    request = providers._llmprovider.chat.call_args.args[0]
    assert json.loads(request.messages[1].content)["pending"] == ["Review the draft", "Which file?"]
    assert json.loads(result[2]) == {
        "previous_request": "Review the draft", "clarification": "Which file?", "current_message": "notes.md",
    }


@pytest.mark.parametrize("failures", [("input_limit",), ("timeout", "input_limit")])
def test_rejected_input_is_not_reattached_to_a_shorter_replacement(router, failures):
    chat = providers._llmprovider.chat
    for reason in failures:
        chat.return_value = providers.LLMResponse(provider_failure=reason).with_error("Private details")
        action, notice, _ = router.route("Expense export\n" * 2500, (), 6000, "medium")
        assert action == "failed" and router.inform(notice)
    assert chat.call_count == len(failures)
    assert "shorter" in notice and "Private details" not in notice
    replacement = "Check duplicates in expenses.csv"
    result = route(router, [("create", {"title": "Expenses"})], replacement)
    assert json.loads(chat.call_args.args[0].messages[1].content)["pending"] is None
    assert result == ["create", "Expenses", replacement]


@pytest.mark.parametrize(
    "decision",
    [
        ("continue_task", {"id": "99", "resolves": "yes"}),
        ("clarify", {"question": "Which invoice?", "resolves": "no"}),
    ],
)
def test_failed_delivery_preserves_pending_clarification(router, decision):
    route(router, [("clarify", {"question": "Which project?"})], "Review")
    assert router.inform("Which project?")
    notice = route(router, [decision], "Send the invoice")[1]
    channels._commchannel.send.side_effect = ValueError("Destination unavailable")
    assert not router.inform(notice)
    result = route(router, [("create", {"title": "Review", "resolves": "yes"})], "Omega")
    assert json.loads(result[2]) == {
        "previous_request": "Review", "clarification": "Which project?", "current_message": "Omega",
    }
