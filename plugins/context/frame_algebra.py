"""Direct frame relations. Graph paths constrain publication without granting access."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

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
    if not node.project or node.source not in {"UserDirective", "AgentDirective"}:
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
        self.index = defaultdict(set)
        self.assignments = defaultdict(dict)
        self._embed_objects = embed_objects
        self._resolved: dict[str, str | None] = {}
        self.targets_by_name = defaultdict(set)
        for node in frames:
            if key := _duplicate_key(node):
                self.index["duplicate", key].add(node.id)
            if node.title:
                self.index["title", node.title].add(node.id)
                # A title can compete for a reference, but only a recorded result can win.
                if key := ev.result_name(node.title):
                    self.index["result", key].add(node.id)
            for result in node.result_names:
                self.index["result", result].add(node.id)
            for artifact in node.provides:
                self.index["output", artifact].add(node.id)
            for step in node.steps:
                self.index["step", step].add(node.id)
            if node.declared:
                work = node.declared
                self.assignments[node.chat, work.scope, work.operation][node.id] = work
            if node.request.casefold().startswith("build "):
                self.index["title", f"{node.title} implementation"].add(node.id)
            # Scope comes from the plan itself, never a hard-coded project dictionary.
            plan = re.fullmatch(r"(build|test|document) (.+?) for ([\w-]+)", node.request.casefold())
            if plan:
                role, subject, scope = plan.groups()
                subject = ev.name(subject)
                for name in (f"{scope} {subject}", f"{scope}'s {subject}",
                             f"{subject} for {scope}", f"{subject} at {scope}"):
                    self.index[role, name].add(node.id)
                    self.targets_by_name[node.chat].add(name)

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
                if plan.target == child or ev.operation(self.frames[child].body):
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
            return peers  # Project facts learned later cannot distinguish copies of one message.
        # Conflicting project claims can block a choice but cannot establish ownership.
        project = node.project
        if kind in {"output", "result"} and len(peers) > 1:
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
        anchors = [("step", q.request)]
        if q.replay_key:
            anchors.append(("duplicate", q.replay_key))
        if q.action in {"extend", "separate", "replace"}:
            anchors.append(("output", q.target))
        if q.action == "transform":
            direct.update(self._targets(q))
        for kind, key in anchors:
            owners = self.owners(q, kind, key)
            if len(owners) == 1:
                direct.update(owners)
        return direct

    def _targets(self, node: Evidence) -> set[str]:
        if node.action == "transform":
            matches = self.owners(node, "result", node.target)
            if len(matches) == 1:
                producer = self.frames[next(iter(matches))]
                if node.target in producer.result_names and producer.status in ev.OPEN | {"Completed"}:
                    return matches
            return set()
        if node.target in self.frames:
            return {node.target}
        if re.fullmatch(ev.FILE, node.target):
            return self.owners(node, "output", node.target)
        return self.owners(node, "title", ev.name(node.target))

    def _inferred_parent(self, child: Evidence, embed: frame_objects.Embed | None) -> str | None:
        """Resolve once across all plan types, including claims that can only veto."""
        if child.id in self.ambiguous_children:
            return None
        role, target = ev.contribution(child.body, self.targets_by_name[child.chat])
        plans = self.owners(child, role, target)
        if child.action == "part" and self._is_assignment(child):
            targets = self._targets(child)
            file_target = re.fullmatch(ev.FILE, child.target)
            if file_target and len(targets) > 1:
                return None
            for fid in targets:
                plan_role = ev.operation(self.frames[fid].body)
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
        steps = self.owners(child, "step", child.request)
        if steps:
            return steps == {parent.id}
        if child.id not in self._resolved:
            self._resolved[child.id] = self._inferred_parent(child, embed)
        return self._resolved[child.id] == parent.id

    @staticmethod
    def _is_assignment(node: Evidence) -> bool:
        return bool(ev.operation(node.body) or node.body.lower().startswith(("subtask of ", "subgoal of ")))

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
        if q.uncertain or p.uncertain or (q.project and p.project and not same_project):
            return None
        if (key := _duplicate_key(q)) and self.owners(q, "duplicate", key) == {p.id}:
            if q.replay_key:
                return Proof("DuplicateOf", "Same chat message and directive")
            return Proof("DuplicateOf", "Same open project work and named deliverable")
        if q.multipart and p.parent != q.id and q.parent != p.id:
            return None
        if q.action in {"resume", "extend", "transform", "replace"} and q.created and p.created > q.created:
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
        if q.action == "transform" and target:
            return Proof("FollowUp", "Transforms a uniquely named result")
        if q.action == "extend" and target:
            observed = q.target in p.outputs if re.fullmatch(ev.FILE, q.target) else p.has_outcome
            if observed or (q.target == p.id and p.has_summary):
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
    graph = EvidenceGraph([q, *others], focus, embed_objects if SUBGOAL in allowed else None)
    history = list(existing)
    excluded = {dst for src, label, dst in history
                if src == q.id and label in {"RelatedButSeparate", "Unrelated"}}
    direct = graph.direct_candidates(q)
    proposals = []
    for p in others:
        if p.id in excluded or (p.id not in direct and p.id not in retrieved):
            continue
        proof = graph.prove(q, p)
        if not proof or proof.label == "Unrelated" or proof.label not in allowed:
            continue
        proposals.append((p.id, proof))
        history.append((q.id, proof.label, p.id))

    blocked = _cycle_edges(q.id, chain(history, graph.links), {proof.label for _, proof in proposals})
    proposals.sort(key=lambda pair: pair[0] not in direct)
    return [{"frameID1": q.id, "frameID2": fid, "class": proof.label,
             "reason": proof.reason, "confidence": 1.0}
            for fid, proof in proposals if (proof.label, fid) not in blocked][:limit]
