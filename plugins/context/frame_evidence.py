"""Recover explicit facts and bounded, scoped action–object pairs from frame snapshots."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

OPEN = {"Active", "Focused", "Suspended", "Blocked"}
FILE = r"[\w./-]+\.[\w-]+"
_ROUTE = re.compile(r"^\[(-?\d+)\]\s*\[(\d*)\]\s*([^:]+):\s*")
_KEY = r"[\w-]+(?:[.:][\w-]+)*"
_PROJECT = re.compile(
    rf"(?i:(?:^|\bfor |\bin |\bon )project) ((?=[A-Z]){_KEY}(?: (?=[A-Z]){_KEY})*)"
    r"(?=$|[,.:](?=\s|$)| (?:from|using|also) )"
)
_INCIDENT = re.compile(rf"(?i:\bincident) ((?=[\w.:-]*\d){_KEY})(?=$| |[,.:](?=\s|$))")
_UNCERTAIN = re.compile(
    r"\b(?:if|unless|when|once|provided that|as soon as|on condition that|or|not|never|"
    r"don't|instead of|except|without|avoid|independent|standalone|cancel|ignore|"
    r"separate|apart|isolated)\b|[?;]| \| |<truncated>", re.I
)
# A cue can describe intent, but cannot by itself identify the other frame.
_EXTEND = r"(?:summarize|translate|revise|extend|explain)"
_ACTIONS = (
    ("separate", r"(?:keep .*?separate from|do not (?:reuse|use)|don't (?:reuse|use)) (.+)"),
    ("disjoint", r"(?:this (?:task )?is )?unrelated to (.+)"),
    ("replace", r"(?:replace|supersede) (.+?) with .+"),
    ("repeat", r"(?:duplicate of|same task as) (.+)"),
    ("resume", r"(?:continue|resume|pick up)(?: work on)?(?: (.+))?|keep going"),
    ("transform", rf"{_EXTEND} (?:these|those) (.+?)(?: into [\w-]+)?"),
    ("transform", r"(?:group|sort) (?:these|those) (.+) by [\w-]+(?: as well)?"),
    ("extend", rf"{_EXTEND} (.+?)(?: into .+)?"),
    ("extend", r"add .+? to (.+)"),
    ("need", r"(?:use|requires?|depends? on|rely on) (.+?)(?: to .+| as (?:an )?input)?"),
    ("need", r"(?:the|a|an) [\w -]+ requires (\S+) as input"),
    ("part", r"(?:subtask of|subgoal of|\w+ .*?\b(?:as part of|within)) (.+)"),
    ("include", r"(?:own|build|plan|create) .+? including (.+)"),
)


def name(text: str) -> str:
    return re.sub(r"^(?:the|a|an|that|this) ", "", text.strip().casefold())


def result_name(text: str) -> str:
    """Only descriptive names can identify results. Preserve separate file and ID lookups."""
    key = re.sub(r"^(?:these|those) ", "", name(text.rstrip(".!")))
    if len(key) < 2 or not any(ch.isalpha() for ch in key):
        return ""
    if key in {"unknown", "none"} or key.startswith("frame-"):
        return ""
    return key if re.fullmatch(r"[\w-]+(?: [\w-]+)*", key) else ""


def _request(raw: str) -> str:
    if raw.startswith("(") and raw.endswith(")"):
        raw = raw[1:-1]
    # Legacy text may append a sibling after the quoted directive.
    sibling = re.match(r'("(?:\\.|[^"\\])*"|_quote_.*?_quote_)\s+\(Deliverable\s', raw)
    if sibling:
        raw = sibling[1]
    return (raw.replace("_quote_", '"').replace("_apostrophe_", "'")
            .replace("_newline_", " ").strip('" ').rstrip(".!"))


def _action(text: str) -> tuple[str, str]:
    for action, pattern in _ACTIONS:
        # A final isolation instruction can veto access even after a task description.
        clause = text.rpartition(". ")[2] if action == "separate" else text
        match = re.fullmatch(pattern, clause, re.I)
        if match:
            target = match[1] or ""
            if action == "transform":
                return action, result_name(target)
            return action, re.sub(r"^(?:the )?(?:results?|output) (?:of|from) ", "", target, flags=re.I)
    return "", ""


def operation(task: str) -> str:
    """Recognize a small set of contributions to named build, test and documentation plans."""
    verb, _, obj = task.casefold().partition(" ")
    if verb == "document":
        return "document"
    if verb in {"test", "verify", "simulate", "check"}:
        return "test"
    if verb not in {"implement", "build", "add", "fix", "enable", "introduce", "write",
                    "create", "run", "execute", "draft", "update", "put"}:
        return ""
    if re.search(r"\b(?:guide|manual|documentation|tutorial|instructions|faq|release notes)$", obj):
        return "document"
    if re.search(r"\b(?:tests?|benchmarks?)$", obj):
        return "test"
    if verb in {"implement", "build", "add", "fix", "enable", "introduce"}:
        return "build"
    return ""


def contribution(text: str, known_targets: set[str]) -> tuple[str, str]:
    """Bind only the direct target. A plan mentioned inside another task is insufficient."""
    front = re.fullmatch(r"for (.+?), (.+)", text, re.I)
    if front:
        # A leading qualifier cannot override a different named destination.
        direct = name(front[2].partition(" ")[2])
        if (direct in known_targets and direct != name(front[1])
                or re.search(r" (?:to|in|for|within|against) ", front[2], re.I)):
            return "", ""
        return operation(front[2]), name(front[1])
    parts = re.split(r" (?:for|to|in|within|against|as part of) ", text, maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return "", ""
    # The destination of a change can be a document about the named product.
    artifact, _, subject = parts[1].casefold().partition(" for ")
    role = operation(parts[0])
    if subject and role and re.fullmatch(r"(?:the )?(?:user's )?(?:manual|guide|documentation)", artifact):
        return "document", name(subject)
    return role, name(parts[1])


@dataclass(frozen=True)
class Work:
    """One required operation on an object within a particular scope."""

    scope: str
    operation: str
    object: str
    qualified: bool = False

    def matches(self, claim: Work) -> bool:
        if (self.scope, self.operation) != (claim.scope, claim.operation):
            return False
        if self.object.casefold() == claim.object.casefold():
            return True
        # An initialism can name the whole object, never an arbitrary substring.
        short, _, suffix = self.object.partition(" ")
        words = claim.object.casefold().removesuffix(" file").split()
        return (len(words) >= 3 and short.isupper()
                and short.casefold() == "".join(w[0] for w in words)
                and (not suffix or suffix.casefold() == words[-1]))


def _work(scope: str, verb: str, obj: str, *, nominal: bool = False) -> Work | None:
    obj = re.sub(r"^(?:the|a|an) ", "", obj, flags=re.I)
    if not re.fullmatch(r"[\w-]+(?: [\w-]+)*", obj):
        return None
    if obj.endswith("sses"):
        obj = obj[:-2]
    elif len(obj) > 3 and obj.endswith("s") and not obj.endswith(("ss", "us", "is")):
        obj = obj[:-1]
    verb = verb.casefold()
    if verb in {"create", "generate", "produce", "make", "render", "mint", "issue",
                "export", "creation", "generation", "production", "rendering", "issuance"}:
        return Work(scope, "produce", obj)
    if verb in {"send", "deliver", "dispatch", "delivery", "outbound"}:
        return Work(scope, "deliver", obj)
    # A regular gerund can also match the same verb outside these families.
    if nominal and not verb.endswith("ing"):
        return None
    return Work(scope, verb.removesuffix("ing") if nominal else verb, obj)


def requested_work(text: str) -> Work | None:
    """Extract a scoped feature request independently of the candidate list."""
    scoped = re.fullmatch(r"(.+) for (?:project )?([\w-]+)", text, re.I)
    front = re.fullmatch(r"for (?:project )?([\w-]+), (.+)", text, re.I)
    if front:
        scope, task = front.groups()
    elif scoped:
        task, scope = scoped.groups()
    else:
        return None
    request = re.fullmatch(r"(?:implement|add|build) (.+)", task, re.I)
    if not request:
        return None
    infinitive = re.fullmatch(r"(?:the )?code to (\w+) (.+)", request[1], re.I)
    if infinitive:
        return _work(scope, *infinitive.groups())
    obj, _, verb = request[1].rpartition(" ")
    if request[1].lower().startswith("outbound "):
        verb, _, obj = request[1].partition(" ")
    return _work(scope, verb, obj, nominal=True)


def declared_work(text: str) -> Work | None:
    """Bind an affirmative responsibility to the component that actually owns it."""
    title, _, clause = text.partition(". ")
    plan = re.fullmatch(r"(?:build|implement|develop) (.+) for (?:project )?([\w-]+)", title, re.I)
    if not plan:
        return None
    subject, scope = plan.groups()
    actor = re.escape(name(subject))
    claim = re.fullmatch(rf"(?:it|(?:the )?{actor}) (?:must|will|needs to) (\w+) (.+)", clause, re.I)
    if not claim:
        return None
    # A narrower or compound assignment can compete with another owner. It
    # cannot establish the whole requested responsibility by itself.
    obj = re.split(r" (?:and|but|by|from|for|to|only|when|if) ", claim[2], maxsplit=1, flags=re.I)
    work = _work(scope, claim[1], obj[0])
    if work and len(obj) > 1:
        return Work(scope, work.operation, work.object, qualified=True)
    return work


@dataclass(frozen=True)
class Evidence:
    """Facts asserted by one frame. Empty identifiers never create shared nodes."""

    id: str
    status: str
    created: str
    parent: str
    source: str
    chat: str
    replay_key: str
    sender: str
    request: str
    body: str  # Request without the project qualifier, used to identify the action.
    title: str
    action: str
    target: str
    project_claims: frozenset[str]
    incident: str
    steps: frozenset[str]
    outputs: frozenset[str]
    provides: frozenset[str]
    requires: frozenset[str]
    result_names: frozenset[str]
    has_outcome: bool
    has_summary: bool
    constraints: str
    uncertain: bool
    multipart: bool
    requested: Work | None
    declared: Work | None

    @property
    def project(self) -> str:
        return next(iter(self.project_claims)) if len(self.project_claims) == 1 else ""


def extract(frame: dict, channel: str = "") -> Evidence:
    """Normalize explicit fields and bounded request cues without consulting other frames."""
    text = re.sub(rf"`({FILE})`", r"\1", _request(frame["deliverable"]))
    route = _ROUTE.match(text)
    chat, message, sender = route.groups() if route else ("", "", "")
    replay_key = ""
    if route:
        text = text[route.end():]
        # Telegram edits reuse the ID. Keep the full stored route and directive
        # so task normalization cannot turn an edit into a replay.
        if (channel in {"", "UNKNOWN", "telegram"} and frame.get("source") == "UserDirective"
                and chat.lstrip("-0") and message.lstrip("0") and text):
            replay_key = frame["deliverable"]
    elif channel in {"irc", "mattermost", "slack"} and frame.get("source") == "UserDirective":
        sender, sep, body = text.partition(": ")
        if sep:
            text = body
        else:
            sender = ""
    text = re.sub(r"^(?:ok,? |please |let's )", "", text, flags=re.I)
    if re.match(r"^(could|can) you ", text, re.I):
        text = text.split(" ", 2)[2].rstrip("?")
    facts = defaultdict(set)
    for key, value in frame.get("entries", ()):
        value = value.strip()
        if value and value.upper() not in {"UNKNOWN", "NONE"}:
            facts[key].add(value)
    for key, pattern in (("project", _PROJECT), ("incident", _INCIDENT)):
        facts[key].update(v for v in pattern.findall(text) if v.upper() not in {"UNKNOWN", "NONE"})

    def single(key):
        return next(iter(facts[key])) if len(facts[key]) == 1 else ""

    multipart = ". " in text
    project = re.escape(single("project"))
    body = re.sub(rf"^for project {project}, | for project {project}(?= |$)", "", text, flags=re.I)
    action, target = _action(body)
    uncertain = bool(_UNCERTAIN.search(text)
                     or (action != "disjoint" and re.search(r"\bunrelated to\b", text, re.I))
                     or any(len(facts[k]) > 1 for k in ("project", "incident")))
    title = re.split(r"\s+(?:using|from|including)\s+", body, maxsplit=1, flags=re.I)[0]
    outputs = frozenset(facts["output"])

    # A planned output is a dependency contract, not an observed result.
    if not uncertain and not multipart:
        if action == "need" and re.fullmatch(FILE, target):
            facts["requires"].add(target)
        if re.match(r"^(?:build|create|write|generate|export|prepare|compile|summarize) ", body, re.I):
            required = re.search(rf"\b(?:using|from) ({FILE})$", body, re.I)
            if required:
                facts["requires"].add(required[1])
        if frame["status"] in OPEN:
            output = re.fullmatch(rf"(?:create|write|generate|export) ({FILE})(?: (?:using|from) {FILE})?", body, re.I)
            if output:
                facts["output"].add(output[1])
    return Evidence(
        id=frame["frameID"], status=frame["status"], created=frame.get("created", ""),
        parent=frame["parentID"],
        source=frame.get("source", ""), chat=chat, replay_key=replay_key, sender=sender,
        request=text, body=body, title=name(title.partition(" ")[2]), action=action, target=target,
        project_claims=frozenset(facts["project"]), incident=single("incident"),
        steps=frozenset(s.rstrip(".!") for s in facts["step"]), has_summary=bool(frame.get("summary")),
        outputs=outputs, provides=frozenset(facts["output"]), requires=frozenset(facts["requires"]),
        result_names=frozenset(filter(None, map(result_name, facts["result"]))),
        has_outcome=bool(outputs or facts["result"] or facts["decision"]),
        constraints=frame.get("constraints", ""), uncertain=uncertain,
        multipart=multipart, requested=requested_work(text) if not multipart else None,
        declared=declared_work(text) if multipart else None,
    )
