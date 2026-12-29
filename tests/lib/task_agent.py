"""Script only model choices. Drive the real context plugin, tools and loop."""

import json

import channels
import providers


class ScriptedAgent:
    """Act as both the model provider and the channel for a scripted conversation."""

    def __init__(self):
        self.requests = []
        self.replies = []
        self.tool_batches = []
        self.fail_next_send = False

    def receive(self):
        return ""

    def send(self, message):
        if self.fail_next_send:
            self.fail_next_send = False
            raise ValueError("Destination unavailable")
        self.replies.append(message)

    def chat(self, request):
        self.requests.append(request)
        response = providers.LLMResponse()
        for index, (name, *values) in enumerate(self.tool_batches.pop(0)):
            parameters = request.get_tool(name).parameters
            arguments = {param.name: value for param, value in zip(parameters, values, strict=True)}
            response.add_tool_call(
                providers.LLMToolCall()
                .with_name(name)
                .with_id(f"action{index}")
                .with_arguments(arguments)
            )
        return response


def setup():
    global agent
    agent = ScriptedAgent()
    channels._commchannel = providers._llmprovider = agent


def queue_tools(*calls):
    """Queue a router or worker response in registered argument order."""
    agent.tool_batches.append(calls)


def last_prompt():
    return " ".join(str(message.content) for message in agent.requests[-1].messages)


def offered_titles_match(*titles):
    payload = json.loads(agent.requests[-2].messages[-1].content)
    tasks = payload["open_tasks_latest_first"] + payload.get("retired_tasks_latest_first", [])
    return [task["title"] for task in tasks] == list(titles)


def turn_counts():
    return [len(agent.requests), len(agent.replies), len(agent.tool_batches)]


def reply_count():
    return len(agent.replies)


def ends_with_autonomous_message(messages):
    return bool(messages and messages[-1].content == "autonomous-only")


def fail_next_delivery():
    agent.fail_next_send = True


def invoice_correction():
    items = " ".join(f"Invoice {i} for {2 * i}." for i in range(1, 65))
    return f"Review {items} Final ceiling 4100."


def last_reply():
    return agent.replies[-1]
