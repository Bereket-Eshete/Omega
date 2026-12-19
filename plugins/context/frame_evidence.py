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
_ACTIONS = (
    ("separate", r"(?:keep .*?separate from|do not (?:reuse|use)|don't (?:reuse|use)) (.+)"),
    ("disjoint", r"(?:this (?:task )?is )?unrelated to (.+)"),
    ("replace", r"(?:replace|supersede) (.+?) with .+"),
    ("repeat", r"(?:duplicate of|same task as) (.+)"),
    ("resume", r"(?:continue|resume|pick up)(?: work on)?(?: (.+))?|keep going"),
    ("extend", r"(?:summarize|translate|revise|rewrite|extend|explain) (.+?)"
               r"(?: (?:into|as(?= an? )) (?P<destination>.+))?"),
    ("extend", r"turn (.+?) into (?P<destination>.+)"),
    ("extend", r"(?:group|sort) ((?:these|those) .+) by [\w-]+(?: as well)?"),
    ("extend", r"add .+? to (.+)"),
    ("need", r"(?:use|requires?|depends? on|rely on) (.+?)(?: to .+| as (?:an )?input)?"),
    ("need", r"(?:the|a|an) [\w -]+ requires (\S+) as input"),
    ("part", r"(?:subtask of|subgoal of|\w+ .*?\b(?:as part of|within)) (.+)"),
    ("include", r"(?:own|build|plan|create) .+? including (.+)"),
)


def name(text: str) -> str:
    return re.sub(r"^(?:the|a|an|that|this) ", "", text.strip().casefold())


def _project_body(text: str, project: str) -> str:
    """Remove only the frame's own project qualifier. Preserve the identifier's case."""
    # A step can name a different, longer project sharing the same prefix.
    if not project or _PROJECT.findall(text) != [project]:
        return text
    prefix = rf"(?i:for project) {re.escape(project)}"
    return re.sub(rf"^{prefix}, | {prefix}(?= |$)", "", text)


def step_key(body: str) -> str:
    """A leading qualifier can change sentence capitalization. Keep the object exact."""
    word, space, rest = body.partition(" ")
    if space and word.isalpha() and word.istitle():
        return word.lower() + space + rest
    return body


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


def _action(text: str) -> tuple[str, str, str]:
    """Return the action, literal reference and optional descriptive result name."""
    for action, pattern in _ACTIONS:
        # A final isolation instruction can veto access even after a task description.
        clause = text.rpartition(". ")[2] if action == "separate" else text
        match = re.fullmatch(pattern, clause, re.I)
        if match:
            target = re.sub(r"^(?:the )?(?:results?|output) (?:of|from) ", "", match[1] or "", flags=re.I)
            # Only discard a simple output format. A longer clause can name
            # another input even when the target is an exact file or frame ID.
            destination = match.groupdict().get("destination")
            if destination and not re.fullmatch(
                r"(?!.*\b(?:from|using|my|with)\b)(?:an? )?(?:[\w-]+ )?[\w-]+", destination, re.I
            ):
                return "", "", ""
            return action, target, result_name(target) if action == "extend" else ""
    return "", "", ""


def reply_name(target: str) -> str:
    """Keep the entire subject of a reference attributed to the assistant."""
    ref = re.fullmatch(r"your (.+)|(.+) you (?:just )?(?:wrote|sent)", target, re.I)
    return result_name(ref[1] or ref[2]) if ref else ""


def eligible_reply(q: Evidence, p: Evidence) -> bool:
    """Only completed, observed answers in the same conversation can be inputs."""
    if (not p.reply or p.status != "Completed" or p.constraints or q.source != "UserDirective"
            or re.search(r"\b(?:not|cannot|unable|declined|refused|rejected|failed)\b", p.summary, re.I)
            or (q.chat, q.sender, q.source, q.project_claims) != (p.chat, p.sender, p.source, p.project_claims)
            or (q.created and p.created > q.created)):
        return False
    return not q.chat or bool(q.replay_key and 0 < p.message < q.message)


def words(text: str) -> set[str]:
    return set(re.findall(r"[\w-]+", text.casefold()))


def mentions_subject(p: Evidence, kind: str, subject: str) -> bool:
    """A recorded result takes precedence over inferred names from the conversation."""
    key = words(subject)
    if p.result_names and not any(key <= words(result) for result in p.result_names):
        return False
    request, answer, summary = map(words, (p.request, p.reply, p.summary))
    if kind == "compare":
        return key <= answer and (key <= request or len(key & summary) >= 2)
    return key <= summary and (kind == "subject" or key <= request or key <= answer)


def matches_reply(q: Evidence, p: Evidence, key: str) -> bool:
    """The completion can corroborate a result name missing from the answer."""
    if not eligible_reply(q, p):
        return False
    if key in p.result_names:
        return True
    subject = words(key)
    if p.result_names or not subject <= words(p.request):
        return False
    answered = subject & words(p.reply)
    return len(answered) >= 2 and (answered == subject or subject <= words(p.summary))


def answer_reference(q: Evidence) -> tuple[str, tuple[str, ...]] | None:
    """Identify a conversational operand, without relaxing task or ownership guards."""
    text = q.body.casefold().rstrip("?")
    if (not q.replay_key or q.constraints or q.source != "UserDirective"
            or q.action in {"separate", "disjoint", "repeat", "resume", "need", "part"}
            or _UNCERTAIN.search(text) or len(q.project_claims) > 1
            or re.search(r"""[:;"‘“]|\b(?:my|mine|attached|uploaded|pasted|another|unrelated)\b""", text)):
        return None
    # An edit of "it" needs the immediately preceding turn. A named
    # component must also occur in the answer being changed.
    comparative = r"(?:(?:more|less) [\w-]+|[\w-]+er)"
    if re.fullmatch(rf"make (?:it|that) {comparative}(?: and {comparative})?", text):
        return "previous", ()
    edit = re.fullmatch(r"(?:\w+, )?(?:remove|replace) (.+?)(?: and replace it)? with .+", text)
    if edit and not q.multipart:
        part = name(edit[1])
        if len(words(part)) >= 2:
            return "previous", (part,)
    # A version must be the object of the request. Don't drop a different
    # source or project qualifier to find a match.
    clause = q.body.rpartition(". ")[2].rstrip("?")
    version = re.search(r"\b(?:the|our) (original|first|final|latest|updated) ([\w-]+)\b", clause, re.I)
    if version:
        prefix = clause[:version.start()].casefold()
        suffix = clause[version.end():].casefold()
        command = re.fullmatch(r"(?:update|edit|revise|show|send)(?: me)? ", prefix)
        question = q.body.endswith("?") and re.fullmatch(
            r"(?:[\w ]+ our \w+, )?(?:what|how|where) \w+ ", prefix)
        if question and re.search(r"\b(?:for|from|using|about|of|in|and)\b|(?<= )[A-Z]", clause):
            return None
        if question or (command and re.fullmatch(r"(?: \w+ly)?", suffix)):
            order, subject = version.groups()
            return ("first" if order.casefold() in {"original", "first"} else "last"), (subject.casefold(),)
    if q.action == "include" and not q.multipart:
        subject = re.search(r"\bfor (?:the|this|that|our) ([\w-]+),?$", q.title)
        if subject:
            return "subject", (subject[1],)
    pair = re.match(r"compare (.+?) and (.+?) (?:we (?:discussed|mentioned)|from earlier)\b", text)
    if pair:
        names = tuple(map(name, pair.groups()))
        if all(len(words(n)) >= 2 for n in names):
            return "compare", names
    return None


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


def plan_aliases(node: Evidence):
    """Names supplied by a plan, scoped to its own subject and project."""
    request = node.request.casefold()
    if request.startswith("build "):
        yield "title", f"{node.title} implementation"
    plan = re.fullmatch(r"(build|test|document) (.+?) for ([\w-]+)", request)
    if plan:
        role, subject, scope = plan.groups()
        subject = name(subject)
        for alias in (f"{scope} {subject}", f"{scope}'s {subject}",
                      f"{subject} for {scope}", f"{subject} at {scope}"):
            yield role, alias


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
        return operation(text), ""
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
        return (self.scope == claim.scope and self.operation == claim.operation
                and self.object.casefold() == claim.object.casefold())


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
    message: int
    replay_key: str
    replay_text: str
    sender: str
    request: str
    body: str  # Request without the project qualifier, used to identify the action.
    title: str
    action: str
    target: str
    result_key: str
    project_claims: frozenset[str]
    incident: str
    steps: frozenset[str]
    outputs: frozenset[str]
    provides: frozenset[str]
    requires: frozenset[str]
    result_names: frozenset[str]
    reply: str
    summary: str
    result_title: str
    has_outcome: bool
    constraints: str
    uncertain: bool
    multipart: bool
    requested: Work | None
    declared: Work | None

    @property
    def project(self) -> str:
        return next(iter(self.project_claims)) if len(self.project_claims) == 1 else ""

    @property
    def explicit_subtask(self) -> bool:
        return self.body.casefold().startswith(("subtask of ", "subgoal of "))


def extract(frame: dict, channel: str = "") -> Evidence:
    """Normalize explicit fields and bounded request cues without consulting other frames."""
    text = re.sub(rf"`({FILE})`", r"\1", _request(frame["deliverable"]))
    route = _ROUTE.match(text)
    chat, message, sender = route.groups() if route else ("", "", "")
    replay_key = ""
    if route:
        text = text[route.end():]
        # The compact route and text can identify rivals, including stored sketches.
        if (channel in {"", "UNKNOWN", "telegram"} and frame.get("source") == "UserDirective"
                and chat.lstrip("-0") and message.lstrip("0") and text
                and "<truncated>" not in text.casefold() and " | " not in text):
            replay_key = frame["deliverable"]
    elif channel in {"irc", "mattermost", "slack"} and frame.get("source") == "UserDirective":
        sender, sep, body = text.partition(": ")
        if sep:
            text = body
        else:
            sender = ""
    reply = frame.get("reply", "")
    if reply and channel == "telegram":
        # Group display names can collide. Require a private routed answer.
        prefix = re.match(rf"^\[{chat}\] \[(?:{message})?\] ", reply)
        reply = reply[prefix.end():] if replay_key and sender and chat.isdecimal() and prefix else ""
    elif channel != "test" or route:
        reply = ""
    text = re.sub(r"^(?:ok,? |please |let's )", "", text, flags=re.I)
    if re.match(r"^(could|can) you ", text, re.I):
        text = text.split(" ", 2)[2].rstrip("?")
    facts = defaultdict(set)
    for key, value in frame.get("entries", ()):
        value = value.strip()
        if value and value.upper() not in {"UNKNOWN", "NONE"}:
            facts[key].add(value)
    references = _PROJECT.findall(text)
    projects = [p for p in references if p.upper() not in {"UNKNOWN", "NONE"}]
    facts["project"].update(projects)
    facts["incident"].update(_INCIDENT.findall(text))

    def single(key):
        return next(iter(facts[key])) if len(facts[key]) == 1 else ""

    multipart = ". " in text
    # Conflicting entries invalidate scope but must not hide the title of a rival.
    project = projects[0] if projects else single("project")
    body = _project_body(text, project)
    action, target, result_key = _action(body)
    conflict = any(len(facts[k]) > 1 for k in ("project", "incident"))
    uncertain = bool(conflict or len(projects) != len(references) or _UNCERTAIN.search(text)
                     or (action != "disjoint" and re.search(r"\bunrelated to\b", text, re.I)))
    title = re.split(r"\s+(?:using|from|including)\s+", body, maxsplit=1, flags=re.I)[0]
    title = name(title.partition(" ")[2])
    outputs = frozenset(facts["output"])
    # A completed decision alone settles a question without producing the named item.
    decision_only = bool(facts["decision"]) and not (outputs or facts["result"])
    result_title = "" if frame["status"] == "Completed" and decision_only else result_name(title)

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
        source=frame.get("source", ""), chat=chat, message=int(message or 0), replay_key=replay_key, sender=sender,
        replay_text=frame.get("raw_directive", replay_key) if replay_key and not conflict else "",
        request=text, body=body, title=title, action=action, target=target, result_key=result_key,
        project_claims=frozenset(facts["project"]), incident=single("incident"),
        steps=frozenset(step_key(_project_body(s.rstrip(".!"), project)) for s in facts["step"]),
        outputs=outputs, provides=frozenset(facts["output"]), requires=frozenset(facts["requires"]),
        result_names=frozenset(filter(None, map(result_name, facts["result"]))), result_title=result_title,
        reply="" if decision_only else reply, summary=frame.get("summary", ""),
        has_outcome=bool(outputs or facts["result"] or facts["decision"] or frame.get("summary")),
        constraints=frame.get("constraints", ""), uncertain=uncertain,
        multipart=multipart, requested=requested_work(text) if not multipart else None,
        declared=declared_work(text) if multipart else None,
    )
