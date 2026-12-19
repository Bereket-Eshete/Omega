"""Direct frame relations. Graph paths constrain publication without granting access."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from pathlib import PurePath

if __package__:
    from . import frame_evidence as ev
    from . import frame_objects
else:  # PeTTa imports plugins from their own directory.
    import frame_evidence as ev
    import frame_objects

Evidence = ev.Evidence
extract = ev.extract

# Only these labels describe the two orientations of a structural fact.
SUBGOAL, PARENT = "SubgoalOf", "ParentOf"
DEPENDS, BLOCKS = "DependsOn", "Blocks"
CONVERSE = {SUBGOAL: PARENT, PARENT: SUBGOAL, DEPENDS: BLOCKS, BLOCKS: DEPENDS}
STRUCTURAL_REASONS = {
    SUBGOAL: "Direct part of the candidate plan",
    PARENT: "Inverse of a supported subgoal",
    DEPENDS: "Requires the identified provider or its output",
    BLOCKS: "Provides an input required by the candidate",
}


@dataclass(frozen=True)
class Proof:
    """Reasons are fixed descriptions of rules, never arbitrary prompt text."""

    label: str
    reason: str


def _duplicate_key(node: Evidence) -> str | tuple | None:
    """Routed requests need message identity. Otherwise compare pending work only."""
    if node.chat:
        return node.replay_key
    if node.uncertain or not node.project or node.source not in {"UserDirective", "AgentDirective"}:
        return None
    if node.status not in ev.OPEN or not node.provides or node.outputs:
        return None
    return (node.project, node.source, node.sender, node.parent, node.incident,
            node.request, node.provides, node.requires, node.constraints)


class EvidenceGraph:
    """Index frame → fact ← frame paths across the session, including competing owners."""

    def __init__(self, frames: list[Evidence], focus: str, embed_objects: frame_objects.Embed | None = None):
        self.focus = focus
        self.frames = {node.id: node for node in frames}
        self.replies = [node for node in frames if node.reply]
        self.index = defaultdict(set)
        self.assignments = defaultdict(dict)
        self._embed_objects = embed_objects
        self._resolved: dict[str, str | None] = {}
        targets_by_name = defaultdict(set)
        for node in frames:
            if key := _duplicate_key(node):
                self.index["duplicate", key].add(node.id)
            if node.title:
                self.index["title", node.title].add(node.id)
            # An unresolved title can block a choice, but cannot prove production.
            if node.result_title:
                self.index["result", node.result_title].add(node.id)
            for result in node.result_names:
                self.index["result", result].add(node.id)
            for artifact in node.provides:
                self.index["output", artifact].add(node.id)
            for step in node.steps:
                self.index["step", step].add(node.id)
            if node.declared:
                work = node.declared
                self.assignments[node.chat, work.scope, work.operation][node.id] = work
            for kind, alias in ev.plan_aliases(node):
                self.index[kind, alias].add(node.id)
                if kind != "title":
                    targets_by_name[node.chat].add(alias)

        self.contributions = {node.id: ev.contribution(node.body, targets_by_name[node.chat])
                              for node in frames}

        # Several plans can include the same child. An ambiguous title
        # cannot prove ownership, but still prevents another plan winning.
        self.ambiguous_children = set()
        for plan in frames:
            if plan.action != "include" or plan.multipart:
                continue
            targets = self._targets(plan)
            if len(targets) > 1:
                self.ambiguous_children.update(targets)
            elif targets:
                child, = targets
                if plan.target == child or self.contributions[child][0]:
                    self.index["include", child].add(plan.id)

        # Live facts have one orientation even when no Relation has been saved.
        self.links = {(node.id, SUBGOAL, node.parent) for node in frames if node.parent in self.frames}
        self.links.update((node.id, DEPENDS, provider)
                          for node in frames for provider in self._suppliers(node))

    def _suppliers(self, node: Evidence) -> set[str]:
        if node.uncertain:
            return set()
        ids = set()
        if node.action == "need" and not node.multipart and node.target in self.frames:
            ids.add(node.target)
        for artifact in node.requires:
            providers = self.owners(node, "output", artifact)
            if len(providers) == 1:
                ids.update(providers)
        return {fid for fid in ids if self.frames[fid].status in ev.OPEN | {"Completed"}
                and self.frames[fid].chat == node.chat and not self.frames[fid].uncertain}

    def owners(self, node: Evidence, kind: str, key: str | tuple) -> set[str]:
        peers = {fid for fid in self.index.get((kind, key), ())
                 if fid != node.id and self.frames[fid].chat == node.chat}
        if kind == "duplicate":
            # A known edit is distinct. A compact sketch can only veto a choice.
            return {fid for fid in peers if self.frames[fid].replay_text in ("", node.replay_text)}
        # Conflicting project claims can block a choice but cannot establish ownership.
        project = node.project
        if node.project_claims and not project:
            return set()
        if kind in {"output", "result", "title", "step"} and len(peers) > 1:
            rivals = {fid for fid in peers if not project or project in self.frames[fid].project_claims}
            if len(rivals) > 1:
                return rivals
        return {fid for fid in peers if self.frames[fid].project == project
                or (kind == "title" and not project)
                or (kind == "include" and not self.frames[fid].project)}

    def direct_candidates(self, q: Evidence) -> set[str]:
        """Live structural neighbors and explicit references can bypass retrieval."""
        direct = {q.target}
        if q.action == "resume" and not q.target:
            direct.add(self.focus)
        for src, _, dst in self.links:
            if src == q.id:
                direct.add(dst)
            if dst == q.id:
                direct.add(src)
        anchors = [("step", ev.step_key(q.body))]
        if q.replay_key:
            anchors.append(("duplicate", q.replay_key))
        if q.target and q.action in {"separate", "replace", "resume", "repeat", "extend"}:
            targets = self._targets(q)
            if len(targets) == 1:
                direct.update(targets)
        for kind, key in anchors:
            owners = self.owners(q, kind, key)
            if len(owners) == 1:
                direct.update(owners)
        return direct

    def _targets(self, node: Evidence) -> set[str]:
        if node.action == "extend":
            return self._result_sources(node)
        if node.target in self.frames:
            return {node.target}
        if re.fullmatch(ev.FILE, node.target):
            return self.owners(node, "output", node.target)
        return self.owners(node, "title", ev.name(node.target))

    def _previous(self, node: Evidence) -> str | None:
        """Resolve the immediately preceding message even if it got no answer."""
        messages = [p for p in self.frames.values() if p.chat == node.chat and p.id != node.id]
        latest = max((p.message for p in messages), default=0)
        ids = [p.id for p in messages if p.message == latest]
        return ids[0] if len(ids) == 1 else None

    def _result_sources(self, node: Evidence) -> set[str]:
        """A file or name must identify the observed result itself. An ID refers to the frame."""
        if key := ev.reply_name(node.target):
            matches = {p.id for p in self.replies if ev.matches_reply(node, p, key)}
            if node.chat and " you just " in node.target.casefold() and self._previous(node) not in matches:
                return set()
            rivals = self.owners(node, "result", key) - matches
            return matches if len(matches) == 1 and not rivals else set()
        if node.target in self.frames:
            return {node.target} if self.frames[node.target].has_outcome else set()
        file = re.fullmatch(ev.FILE, node.target)
        kind, key = ("output", node.target) if file else ("result", node.result_key)
        matches = self.owners(node, kind, key)
        if len(matches) != 1:
            return set()
        producer = self.frames[next(iter(matches))]
        if file:
            return matches if key in producer.outputs else set()
        if producer.status not in ev.OPEN | {"Completed"}:
            return set()
        # A title such as "map" needs a corresponding, uniquely owned output like map.svg.
        if key in producer.result_names or any(
            re.fullmatch(ev.FILE, path) and PurePath(path).stem.casefold() == key
            and self.owners(node, "output", path) == matches for path in producer.outputs
        ):
            return matches
        return set()

    def answer_sources(self, q: Evidence, history: list[tuple[str, str, str]]) -> set[str]:
        """Resolve references only against observed answers, including older versions."""
        ref = ev.answer_reference(q)
        if not ref:
            return set()
        kind, subjects = ref
        eligible = {p.id: p for p in self.replies if ev.eligible_reply(q, p)}
        if not eligible:
            return set()
        prior = self._previous(q)
        if kind in {"previous", "subject"} and prior not in eligible:
            return set()
        if kind == "previous":
            if eligible[prior].uncertain:
                return set()
            if subjects and not re.search(rf"\b{re.escape(subjects[0])}\b", eligible[prior].reply, re.I):
                return set()
            return {prior}

        # A revision can disambiguate two matching answers. Neither recency
        # nor a path through unrelated frames authorizes a new source.
        revisions = {(a, b) for a, rel, b in history if rel == "FollowUp"}
        chosen = set()
        for subject in subjects:
            matches = {p.id for p in eligible.values() if ev.mentions_subject(p, kind, subject)}
            if kind == "subject":
                matches = {fid for fid in matches if prior == fid or (prior, fid) in revisions}
            if self.owners(q, "result", subject) - matches:
                return set()
            links = {(a, b) for a, b in revisions if a in matches and b in matches
                     and eligible[a].message > eligible[b].message}
            roots = matches - {a for a, _ in links}
            if len(roots) != 1:
                return set()
            if kind == "first":
                if any(a in roots and b not in eligible for a, b in revisions):
                    return set()
                chosen.update(roots)
            elif kind == "compare":
                # Each side must independently name one subject. Prefer its
                # most recent matching answer over stale details in an earlier draft.
                chosen.add(max(matches, key=lambda fid: eligible[fid].message))
            else:
                latest = matches - {b for _, b in links}
                if len(latest) != 1 or any(b in latest and a not in eligible for a, b in revisions):
                    return set()
                chosen.update(latest)
        return chosen if len(chosen) == len(subjects) else set()

    def _inferred_parent(self, child: Evidence, embed: frame_objects.Embed | None) -> str | None:
        """Resolve once across all plan types, including claims that can only veto."""
        if child.id in self.ambiguous_children:
            return None
        role, target = self.contributions[child.id]
        plans = self.owners(child, role, target)
        if child.action == "part" and self._is_assignment(child):
            targets = self._targets(child)
            file_target = re.fullmatch(ev.FILE, child.target)
            if file_target and len(targets) > 1:
                return None
            for fid in targets:
                plan_role = self.contributions[fid][0]
                # An unknown role can veto a title match. A named file has a recorded producer.
                if role and not plan_role and not file_target:
                    return None
                if not role or plan_role in ("", role):
                    plans.add(fid)
        plans.update(self.owners(child, "include", child.id))

        work = child.requested
        if not work or len(plans) > 1:
            return next(iter(plans)) if len(plans) == 1 else None
        claims = self.assignments.get((child.chat, work.scope, work.operation), {})
        eligible = {fid for fid, claim in claims.items()
                    if not claim.qualified and self.frames[fid].status in ev.OPEN}
        if not plans and not eligible:
            return None
        exact = {fid for fid, claim in claims.items() if work.matches(claim)}
        if len(plans | exact) > 1:
            return None
        pairs = {fid: (work.object, claim.object) for fid, claim in claims.items() if fid not in exact}
        strong, possible = frame_objects.compare(set(pairs.values()), embed)
        contenders = plans | exact | {fid for fid, pair in pairs.items() if pair in possible}
        if len(contenders) != 1:
            return None
        owner, = contenders
        if owner in plans:
            return owner
        return owner if owner in eligible and (owner in exact or pairs[owner] in strong) else None

    def _part(self, child: Evidence, parent: Evidence, embed: frame_objects.Embed | None = None) -> bool:
        if child.parent not in ("", "UNKNOWN"):
            return child.parent == parent.id
        if child.multipart:
            return False
        if child.action == "part" and child.target in self.frames:
            return child.target == parent.id and self._is_assignment(child)
        steps = self.owners(child, "step", ev.step_key(child.body))
        if steps:
            return steps == {parent.id}
        if child.id not in self._resolved:
            self._resolved[child.id] = self._inferred_parent(child, embed)
        return self._resolved[child.id] == parent.id

    def _is_assignment(self, node: Evidence) -> bool:
        return bool(self.contributions[node.id][0] or node.explicit_subtask)

    def prove(self, q: Evidence, p: Evidence) -> Proof | None:
        """Choose a supported directed edge. Exclusion and replacement take precedence."""
        if q.id == p.id or q.chat != p.chat:
            return None
        same_project = bool(q.project and q.project == p.project)
        same_incident = bool(q.incident and q.incident == p.incident)
        target = self._targets(q) == {p.id} if q.target else (
            q.action == "resume" and p.id == self.focus and q.sender == p.sender and q.source == p.source
        )
        if q.action == "disjoint":
            return Proof("Unrelated", "Explicitly disjoint task") if target else None
        if q.action == "separate":
            return Proof("RelatedButSeparate", "Explicit instruction to isolate this work") if target else None
        if q.project and p.project and not same_project:
            return None
        # A replay is an identity check, independent of what the message asks.
        if (key := _duplicate_key(q)) and self.owners(q, "duplicate", key) == {p.id}:
            if not q.replay_key:
                return Proof("DuplicateOf", "Same open project work and named deliverable")
            if q.replay_text and q.replay_text == p.replay_text:
                return Proof("DuplicateOf", "Same chat message and directive")
        if q.uncertain or p.uncertain:
            return None
        if q.multipart and p.parent != q.id and q.parent != p.id:
            return None
        if q.action in {"resume", "extend", "replace"} and q.created and p.created > q.created:
            return None
        if q.action == "replace":
            if target and (q.target == p.id or not p.constraints):
                return Proof("Supersedes", "Replaces the identified task")
            return None
        if q.action == "repeat" and target:
            return Proof("DuplicateOf", "Explicit repeat of the same task")
        if q.action == "resume":
            if target and p.status in ev.OPEN:
                return Proof("ContinuationOf", "Resumes the identified unfinished task")
            return None
        if q.action == "extend" and target:
            return Proof("FollowUp", "Extends an identified result or completed work")
        # A contradiction vetoes the pair, even if a weaker rule would match.
        for label, forward, reverse in (
            (SUBGOAL, self._part(q, p, self._embed_objects), self._part(p, q)),
            (DEPENDS, (q.id, DEPENDS, p.id) in self.links, (p.id, DEPENDS, q.id) in self.links),
        ):
            if not forward and not reverse:
                continue
            if forward and reverse:
                return None
            chosen = label if forward else CONVERSE[label]
            if (chosen == SUBGOAL and q.id in self._resolved and q.requested and p.declared
                    and not q.requested.matches(p.declared)):
                return Proof(chosen, "Unique owner of the same scoped action with an equivalent output")
            return Proof(chosen, STRUCTURAL_REASONS[chosen])
        if p.multipart or q.multipart:
            return None
        if same_incident:
            return Proof("SameFailureCluster", "Shared incident identifier")
        if same_project:
            return Proof("SameProject", "Shared project identifier")
        return None


def _reachable(start: str, adjacency: dict[str, set[str]]) -> set[str]:
    seen, pending = set(), [start]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(adjacency.get(node, ()))
    return seen


def _cycle_edges(query: str, edges: Iterable[tuple[str, str, str]],
                 labels: set[str]) -> set[tuple[str, str]]:
    """A proposal Q → P already gives one leg. Look only for paths P → Q."""
    incoming = {label: defaultdict(set) for label in labels & CONVERSE.keys()}
    if not incoming:
        return set()
    for src, label, dst in edges:
        if label in incoming:
            incoming[label][dst].add(src)
        inverse = CONVERSE.get(label)
        if inverse in incoming:
            incoming[inverse][src].add(dst)
    return {(label, fid) for label, paths in incoming.items() for fid in _reachable(query, paths)}


def compose(query: dict, candidates: dict[str, dict], retrieved: set[str],
            allowed: set[str], focus: str, limit: int, channel: str = "",
            existing: Iterable[tuple[str, str, str]] = (),
            embed_objects: frame_objects.Embed | None = None) -> list[dict]:
    """Check proposed direct edges against the session before ranking and limiting."""
    q = extract(query, channel)
    others = [extract(frame, channel) for frame in candidates.values()]
    # A tool-created Telegram task may have no route. Focus can still belong
    # to a previous chat, so it cannot supply the missing identity.
    if channel == "telegram":
        if not q.chat and q.source != "AgentDirective":
            return []
        others = [p for p in others if p.chat or p.source == "AgentDirective"]
    graph = EvidenceGraph([q, *others], focus, embed_objects)
    history = list(existing)
    excluded = {dst for src, label, dst in history
                if src == q.id and label in {"RelatedButSeparate", "Unrelated"}}
    direct = graph.direct_candidates(q)
    proposals = []
    for p in others:
        if p.id in excluded or (p.id not in direct and p.id not in retrieved):
            continue
        proof = graph.prove(q, p)
        if not proof or proof.label == "Unrelated":
            continue
        proposals.append((p.id, proof))
        history.append((q.id, proof.label, p.id))

    comparison = False
    if not proposals and graph.replies:
        sources = graph.answer_sources(q, history)
        if sources and not excluded.intersection(sources) and len(sources) <= limit:
            comparison = len(sources) > 1
            proof = (Proof(DEPENDS, "Named input to a comparison of earlier answers") if comparison
                     else Proof("FollowUp", "References an observed answer in this conversation"))
            proposals.extend((fid, proof) for fid in sorted(sources))

    blocked = _cycle_edges(q.id, chain(history, graph.links), {proof.label for _, proof in proposals})
    # A comparison needs both inputs even when only one dependency would cycle.
    if comparison and any((DEPENDS, fid) in blocked for fid, _ in proposals):
        return []
    proposals.sort(key=lambda pair: pair[0] not in direct)
    return [{"frameID1": q.id, "frameID2": fid, "class": proof.label,
             "reason": proof.reason, "confidence": 1.0}
            for fid, proof in proposals if proof.label in allowed and (proof.label, fid) not in blocked][:limit]
