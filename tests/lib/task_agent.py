"""Script only model choices. Drive the real context plugin, tools and loop."""

import json

import channels
import providers


class Agent:
    def __init__(self):
        self.requests = []
        self.replies = []
        self.steps = []
        self.fail_next = False

    def receive(self):
        return ""

    def send(self, message):
        if self.fail_next:
            self.fail_next = False
            raise ValueError("Destination unavailable")
        self.replies.append(message)

    def chat(self, request):
        self.requests.append(request)
        response = providers.LLMResponse()
        step = self.steps.pop(0)
        for index, (name, *values) in enumerate(step):
            params = request.get_tool(name).parameters
            arguments = {p.name: v for p, v in zip(params, values, strict=True)}
            response.add_tool_call(providers.LLMToolCall().with_name(name)
                                   .with_id(f"action{index}").with_arguments(arguments))
        return response


def setup():
    global agent
    agent = Agent()
    channels._commchannel = providers._llmprovider = agent


def batch(*calls):
    """Queue a worker response with arguments in registered tool order."""
    agent.steps.append(calls)


def plan(action, value, state="", summary="", resolves=""):
    args = [action, value]
    if resolves:
        args.append(resolves)
    batch(args)
    if state:
        batch(("send", summary), (state, summary))


def prompt():
    return " ".join(str(m.content) for m in agent.requests[-1].messages)


def offered(*titles):
    payload = json.loads(agent.requests[-2].messages[-1].content)
    tasks = payload["open_tasks_latest_first"] + payload.get("retired_tasks_latest_first", [])
    return [t["title"] for t in tasks] == list(titles)


def counts():
    return [len(agent.requests), len(agent.replies), len(agent.steps)]


def replies():
    return len(agent.replies)


def tail(messages):
    return bool(messages and messages[-1].content == "autonomous-only")


def fail_delivery():
    agent.fail_next = True


def correction():
    items = " ".join(f"Invoice {i} for {2*i}." for i in range(1, 65))
    return f"Review {items} Final ceiling 4100."


def last_reply():
    return agent.replies[-1]
