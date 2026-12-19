# Context frames

This plugin supplies frame-based working context, frame management tools, and
frame result recording. It owns the frame state, Python helpers, relation
backend, and runtime prompt in this directory.

## How frame composition works

When Omega admits a frame, [the composer](frame_relation.py) uses Chroma and
the configured embeddings to retrieve candidates. The [symbolic rules](frame_algebra.py)
decide which links to publish without a chat model. Chroma distance ranks candidates.
The latest live snapshot wins over the stored sketch. A stored sketch alone
can lack constraints, results or status changes recorded after admission.
Unique message replays, direct frame references, recorded steps, identified
dependencies, output references and the focus of an unqualified resume can
take priority over the shortlist. An explicit instruction to isolate, replace,
resume or repeat a task can also identify it by a unique title in scope.
The normal limit is five frames.

When the new frame takes focus, the agent receives the actual user request
in its user message. If another frame remains focused, that message carries
only an admission notice. Neither behavior grants access to an earlier frame.

MeTTa passes live frames as nested fields so punctuation in messages cannot
change frame boundaries. Stored Chroma sketches still use the text format.
On Telegram, user-directed frames need a chat ID to participate in composition.
A tool-created task without a route stays separate even if a frame is focused.

The [extractor](frame_evidence.py) reads the query **Q**, candidates **P** and
other session frames. A frame carries its source, scope, task and state. A temporary
graph indexes message identities, titles, plans, steps, outputs and named
results by their owners. For example,
`Q → requires → prices.csv ← provides ← P` supports `DependsOn(Q, P)`
only when the scope matches and P is the unique provider. A competing writer
outside the shortlist can invalidate that inference. If Q has no project,
all writers of that path in the same chat count toward ambiguity. Only a
sole writer with no project can match. A frame claiming two projects can
block a file, result or title match in either project, but cannot win it.
The graph is discarded after admission.
Only direct outgoing `Relation` atoms are saved in MeTTa.

For example, “Build the kiosk for Pine. It must produce receipts.” assigns
receipt production to the kiosk. “Implement receipt generation for Pine” can
therefore be its subgoal. A component that validates receipts is a different
candidate. Explicit parent IDs and unique recorded steps take priority.
Otherwise the graph checks all possible owners together, including named
plans, plans that explicitly include the task and declared responsibilities.
If they disagree, it withholds the inferred link in either direction.

With the Local provider, [object comparison](frame_objects.py) can support
`SubgoalOf` when the chat, scope and action already agree. For example, a plan
that must create thumbnail images can own a request for thumbnail generation.
The composer compares short object descriptions, their wording in a shared
sentence, and the final noun or a single changed modifier. The thresholds
are specific to Omega's local E5 model. No extra text goes to an external
provider.

A weaker match or a spelling that differs only in spacing can flag a rival
owner. Neither can establish ownership by itself. The graph checks all rivals,
including qualified assignments outside the shortlist. It encodes at most one
batch of 64 distinct strings per admission.

Without local object comparison, a sole exact match can still win. Matching
initials alone cannot establish ownership. If another plan claims the same
action in the same chat and scope, the composer withholds the inferred parent.
For example, “send SMS” and “deliver
text messages” could describe the same work. This rule also applies when
comparison fails or exceeds the batch limit. Explicit parent IDs and unique
recorded steps remain usable even when local retrieval fails.

The existing `ctx-add-result variant metrics` tool can record facts. Use
`output` for a produced path, `requires` for a required input, `step` for
an agreed plan step, `project` or `incident` for an established identifier,
and `result` or `decision` for an outcome. The composer reads these entries
from the live snapshot without re-embedding the frame.

Record results before completing or switching frames. During an agent request,
`ctx-add-result` checks that the frame captured by `BeforeRequest` is still
current. If focus moved to another frame, the tool returns
`RESULT-REJECTED-FRAME-CHANGED` without writing to either frame. Wait for the
next request before recording results for the newly focused frame.

After verifying an export, record `(ctx-add-result "output" "prices.csv")`
on the producing frame before completing it. “For project Oak, use prices.csv
to prepare a budget” then identifies the project and input at admission.
A note mentioning the file cannot establish ownership. Use the exact path
or versioned identifier because the composer does not check the filesystem.

Record a result by name with `(ctx-add-result "result" "ticket sales")`.
“Summarize the ticket sales” and “Summarize those ticket sales” both look
for the same result in the same chat and project. A second producer or an
unresolved matching title blocks the link, even outside the shortlist.
A completed task that recorded only a decision, such as a rejected deletion,
does not compete for the data. A title alone cannot establish ownership.
“Revise the map” can still identify “Draw a map” when that frame uniquely
produced `map.svg` and the filename stem matches the title.
For transformations the extractor accepts a short output format such as
“French” or “a travel guide”. A longer clause may supply a different input.
The composer then withholds the result lookup, even for files and frame IDs.

### Referring to earlier answers

The agent often sends a reply in one tool batch and completes the frame in
the next. The plugin pairs those actions by the frame captured at
`BeforeRequest`. A switch, a competing send or a failed completion invalidates
the pending answer. A completion summary alone cannot establish a reply.
A successful tool return records production without confirming delivery.

The session retains up to 16 completed answer excerpts of 1,200 characters
each outside Chroma. Idle steps leave completed answers intact. The composer
checks the live owner, sender, chat, project and status before using an
excerpt. Private Telegram replies must match the chat and any supplied
message ID. Bare sends require a known authenticated owner. Group chats do
not use this fallback.

A request such as “Rewrite the River Fair invitation you just wrote” can
identify the preceding answer even if the answer says “Join us at River
Fair”. The original request and summary name the invitation, and at least
two subject words appear in the answer. A recorded result can also supply
the name. The test channel supports this named edit without a Telegram route.

When ordinary proofs produce no links, the composer can resolve a limited
set of conversational references in private Telegram messages. A short
comparative edit refers to the preceding turn. A named component must occur
in that answer. Original and latest versions use direct `FollowUp` links
between matching outputs to rule out alternatives. A comparison of two
named subjects requires both inputs. An ambiguous comparison such as
“Compare the two things we discussed” supplies neither. These are bounded
language heuristics. They can miss paraphrases and can mistake a shared
description for the same subject.

Record an agreed step on its owning plan with `(ctx-add-result "step" "Book the choir")`.
When that plan belongs to project Larch, “For project Larch, book the choir”
identifies the same step. Matching checks the project separately and permits
sentence capitalization of the first word. The remaining text, including
case-sensitive file names, must match. A second owner in scope vetoes the choice.

## Relational algebra

Let **F** be the frame IDs represented by the query, live snapshots and
retrieved sketches. Let **L** be the 12 labels below. For a fixed admission,
the composer defines a partial function **F × F ⇀ L**.
It considers distinct frames in the same chat and selects at most one label
for each ordered pair **(Q, P)**. An internal `SubFrame` and its goal belong
to their owning frame. Their existence supplies no evidence of a second
full frame or a parent link.

### Direct evidence

Write **H(Q, P)** for “Q is a direct part of P” and **D(Q, P)** for
“Q requires P”. The converse **R⁻¹(Q, P)** means **R(P, Q)**.
Key equality requires one complete known value on each frame and agreement
between them. Dotted identifiers retain their suffixes. Empty result entries
provide no evidence. When a directive contains an unresolved “unrelated to”
clause, shared keys cannot grant access.
**T(Q, P)** allows missing creation times
and otherwise requires **created(P) ≤ created(Q)**.

| Label from Q to P | Required evidence or operation | Prompt level alone |
| --- | --- | --- |
| DuplicateOf | A unique message replay, an explicit duplicate reference to P, or a unique match for the same pending work without a chat route. | Working |
| ContinuationOf | T and a request to resume an identified open P. A bare resume requires compatible focus, sender and source. | Working |
| FollowUp | T and a request extending a uniquely identified result of P. A file requires a recorded output. An explicit frame ID can also refer to a decision or completion summary. | Working |
| SubgoalOf | H, supported by a parent ID, a unique recorded step, an explicit assignment or a uniquely matching scoped plan or responsibility. | Working |
| ParentOf | H⁻¹. Apply the same direct part test with P as child. | Working |
| DependsOn | D, supported by a required frame ID or a unique eligible provider of a required input. Both resolved inputs of a named comparison qualify. A promised output can establish need before delivery. | Dependency |
| Blocks | D⁻¹. P requires Q. This leaves both statuses unchanged. | Dependency |
| Supersedes | T and an explicit replacement of P. Replacing a constrained frame requires its ID. | Reference without history |
| SameProject | Key equality for the project ID. | Reference |
| SameFailureCluster | Key equality for the incident ID. Similar symptoms alone are insufficient. | Reference |
| RelatedButSeparate | An explicit instruction to isolate this work from P. Save a directed exclusion. | Excluded |
| Unrelated | Explicit disjointness. Omit the pair from new proposals. | Excluded if stored |

The table describes evidence. [Rule order](frame_algebra.py) decides which
proof wins. Explicit isolation and disjointness are checked first. An existing
exclusion vetoes only the same ordered pair. The final sentence of a task can
name a frame to exclude. If the target is unclear, the composer withholds
context without recording exclusions for the whole project or incident.

Telegram edits keep their message ID. A replay requires a unique match on the
original user directive, including chat, nonzero message ID, sender and
whitespace. A question can be replayed. A merged message, a truncated preview
or a compacted search document alone cannot establish a replay. A second
possible copy in search history can still make the match ambiguous. Without
a chat route, both frames must still be open and plan the same file, with no
recorded output and matching project, source, sender, parent, incident,
request, inputs and constraints in the available snapshots. Repeating a
completed export can mean a fresh run. A shared project still supports
`SameProject` in that case.

Among structural and shared facts the priority is hierarchy, dependency,
incident, then project. Within a structural family, the composer tries the
next rule if neither direction is supported. One supported direction selects
its label. Two supported directions veto the pair. The allowed-label filter runs
after proof selection and cannot promote a weaker label.

Key equality is symmetric and transitive on frames with a known key.
Published labels need neither property. If A, B and C share a project
and only A and C share an incident, A → B and B → C can both be
`SameProject` while A → C is `SameFailureCluster`.

### Paths and cycles

For each label **r**, collect ordered pairs **Rᵣ** from saved links, live
parent and requirement facts, and the entire batch of proposed links.
Saved paths can traverse IDs absent from **F**. A saved link alone cannot
prove a fresh proposal. Normalize the four structural labels into two
independent graphs.

```text
G_H = R_SubgoalOf ∪ (R_ParentOf)⁻¹     child → parent
G_D = R_DependsOn ∪ (R_Blocks)⁻¹       consumer → provider
```

In either graph **G**, the relational product **G²** contains **(a, c)**
when some **b** connects **(a, b)** and **(b, c)** in **G**. Its transitive
closure **G⁺ = G ∪ G² ∪ G³ ∪ …** represents reachability. The cycle check
rejects a proposed normalized edge **(a, b)** exactly when **(b, a) ∈ G⁺**.
The proposal already provides the outward edge, so a single search per
proposed structural label suffices to find all paths back to the query.
Check the full batch before filtering labels or limiting results, since two
proposals can close a cycle together. Existing edges remain unchanged.

For example, saved links `SubgoalOf(A, B)` and `ParentOf(C, B)` make C
an ancestor of A. The path rules out `SubgoalOf(C, A)`. It grants A no
access to C and implies no dependency. No label automatically publishes
its converse or a multi-hop link.

### Evaluating proposals

The [labeled cases](../../tests/res/frame_composition_eval.json) pair each of
the 12 relationships with a control. Each case includes the candidate, incoming
message, evidence, expected proof and prompt access. An optional `entry` is a
recorded result. If a `rival` is present, it records the same entry but stays
outside the retrieval shortlist.

Run `python3 -m pytest tests/test_frame_provider_integration.py` to check the
proof, including the difference between `Unrelated` and `null` (no proof).
Run `sh tests/mettatest.sh` with PeTTa configured to exercise the same cases
through the plugin. The test supplies a fixed shortlist, checks the exact
stored edges at admission, then switches to the new frame and checks its
related context. Admission must preserve focus, status and frame hierarchy.
The examples check specific rules. They do not estimate accuracy on arbitrary
requests.

For offline evaluation, call `frame_algebra.compose` with parsed snapshots,
candidate IDs, allowed labels, focus, limit and optional prior edges as
`(source, label, target)` tuples. To enable object comparison, pass
`embed_objects` as a function that maps a list of strings to the corresponding
local E5 vectors. The composer returns proposals without writing to Chroma,
changing a frame or updating the relation space.

Free-text matching is deliberately limited. It recognizes direct requests,
explicit references and a few named plan types such as building, testing and
documentation. It also recognizes simple assignments to a named component
and direct statements of what it must produce or deliver. It cannot reliably
resolve arbitrary paraphrases, conditions or multiple actions in one message.
An undecided pair has no proof. An explicit `Unrelated` proof also yields
no published link. `Confidence 1.0000` records a rule match, with no estimate
of semantic probability. Later results can inform new admissions. Existing
edges are not recomputed when a frame changes.

## Prompt access

For each ordered pair **(Q, P)**, [MeTTa](contextframe.metta) collects
the set of stored outgoing labels. Combining sets by union makes order
and duplicates irrelevant to access. The decision is equivalent to taking
the maximum under this precedence order.

```text
Absent < Reference < Dependency < Working < Replacement < Veto
```

The empty set starts at Absent. An unknown label or either exclusion
contributes Veto. Both Absent and Veto deny access, but only Veto overrides
positive labels. `Supersedes` contributes Replacement, which gives Reference
without history. This distinction matters when combining labels.
`FollowUp` combined with `SameProject` gives Working, while `FollowUp`
combined with `Supersedes` gives Reference without history.

The prompt includes up to five distinct related frames. Working context
includes the goals and constraints fields. Dependency context omits both
and retains deliverables. Reference context also omits the deliverables
field. All three can include status, results and a completion summary.
History, when included, may still mention values from omitted fields.

Related content retains its source frame, status and relation direction.
Composition does not merge goals, change focus or complete related frames. It uses
the current session's active and completed frame spaces. Links to older Chroma
sketches without a full frame in those spaces do not contribute content.
Related history includes recorded tool batches, including the batch that completed
the frame.

The [entry point](context.metta) handles plugin startup and configuration.
[contextframe.metta](contextframe.metta) owns frame state and operations;
[contextframeskill.metta](contextframeskill.metta) registers the frame tools
and provides their wrappers and usage guidance.

Context frames are disabled by default. The interactive launcher asks whether
to enable them. For an explicit startup selection, use:

```sh
scripts/omega start -d omega:dev -p OpenAI -t telegram --context-frame enabled
```

Use `--context-frame disabled` for ordinary conversation history and direct
user messages. Changing the selection requires restarting Omega; existing
containers retain their startup selection.

When enabled, a missing or broken frame dependency stops startup and reports
the import error instead of falling back to ordinary conversation history.

For standalone startup, pass `contextFrame=enabled`, set
`OMEGA_contextFrame=enabled`, or set `contextFrame: enabled` in
`config/config.yaml`. The launcher also forwards `OMEGA_contextFrame` when set.
Explicit launcher selection takes precedence over environment and YAML values.
The plugin must remain listed in `config/plugins.yaml` to enable frame mode.

If you customized `memory/prompt_context_frame.txt`, copy those changes to
`plugins/context/prompt_context_frame.txt` before rebuilding the image. Frame
mode now reads its runtime prompt from the plugin directory.

When enabled, `loadOmegaPlugin` initializes frame state, registers frame tools,
and selects the frame context provider. The provider admits input before the
prompt is built, renders the current projection on every request, records tool
results against their originating frame, and handles Fast/Slow idle behavior.
The frame prompt includes `LOOPS_REMAINING`, the active iterations available
before going idle, including the current iteration.
Detailed frame history is capped per frame by `maxFrameHistoryEvents` (default
100 in `config/config.yaml`). Older events are archived in `memory/history.metta`
before pruning; the frame summary retains a bounded directive/decision/outcome
rollup and timestamp range. Use the `episodes` skill with a timestamp from the
pruning notice to retrieve archived details.
When disabled, it registers nothing and the default context provider remains
active.

The callback interface and ordinary history/message behavior live in
[`src/context_provider.metta`](../../src/context_provider.metta).

See the [context provider API](../../docs/reference-plugin-api.md#context-providers)
for the interface between the plugin and the core loop.
