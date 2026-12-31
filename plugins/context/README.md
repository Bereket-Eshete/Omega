# Context frames

This plugin supplies frame-based working context, frame management tools, and
frame result recording. It owns the frame state, Python helpers, and runtime
prompt in this directory.

Enabling `contextFrame` gives each task its own working frame. There is no
separate ownership setting. A new message can continue a task, start
independent work, or require clarification.

## How a message gets a frame

1. [The router](task_routing.py) normally calls the configured provider once
   before the normal agent loop. Each routing attempt requests at most
   1,024 output tokens and low reasoning effort. Lower configured limits
   still apply. The worker keeps its configured settings.
   The router supplies the message and two lists of user tasks, each
   most recent first. Open tasks include a temporary ID,
   title and status. Retired tasks include only a temporary ID and title.
   The router sees up to 4,096 JSON characters of the pending exchange.
   For longer exchanges it sees excerpts of the original request, the
   latest question and answer, and the outstanding question. The current
   message stays intact. Routing does not search Chroma or load full frames.
2. The provider proposes one action. `create` supplies a short title, even for
   a standalone question. `continue_task` selects a listed ID to continue an
   open task or reopen a retired task for further work. Titles can coincide
   and stay stable through corrections. For a question about a retired result,
   `ask_about_result` starts a separate frame with a reference to the retired
   task and leaves the original unchanged. `clarify` asks the user directly,
   without changing focus or running the worker. The router retries an
   invalid decision once. The provider handles its own retries.
   On a routing failure, Omega keeps the pending exchange or saves the
   request for a retry. If the provider explicitly rejects the input size,
   Omega asks for a shorter request or a file. It keeps any earlier exchange
   and leaves the rejected input out of the replacement request.
   If the channel rejects a question, Omega keeps the user's input without
   recording that question as delivered. If a new topic would replace a
   pending exchange, the previous exchange takes priority on delivery failure.
   When the user resolves a clarification, the worker receives the full
   request and answers. Independent tasks receive only their own message.
3. [The scheduler](task_frames.metta) focuses just the selected frame.
   The agent receives its ordinary prompt, skills, current frame, outstanding
   tool feedback and new instruction.
   The task retains the full instructions across tool calls and interruptions
   until the agent pauses, blocks or finishes the request. Idle iterations
   skip routing. The worker sees the latest task summary and the most recent
   saved results in chronological order.

Use task routing with one user in a private conversation per Omega instance.
The router shares one list of tasks and one pending clarification across all
messages accepted by the configured channel. In a shared chat or across
multiple chats, a message could resume another user's work.

## Lifecycle

Only one task occupies the hot cache. User tasks run in Fast mode ahead of
Slow autonomous work. An interruption saves the current task and its tool
feedback. The scheduler resumes runnable work when the foreground task
releases focus. With no runnable work, the agent can start an autonomous
task through `new-autonomous-frame`. The prompt tells the agent to stay
quiet during idle inspection and autonomous goal creation. Tools can still
send status messages during execution.

`show-frame-index`, `show-active-framespace` and `show-completed-framespace`
show user frames during user work. During autonomous work or idle time they
show only autonomous frames.

| Agent action | What happens after the current tool batch |
| --- | --- |
| `new-frame` | Queue an additional independent user request. The description supplies the title. The current task keeps focus. This requires an active user task. |
| `switch-frame` | Call alone to switch to a visible Active frame in the current mode. Each task keeps its own feedback. Suspended and blocked work requires new input. |
| `switch-mode` | Toggle Fast/Slow mode without changing focus. New user input still takes priority. |
| `send` | Deliver a progress update or answer. Sending alone leaves the frame active and focused. |
| `suspend-task` | Protect unfinished work that the user deliberately paused. |
| `block-task` | Protect work waiting for specific input or approval. |
| `complete-goals-stm` or `complete-goals-ltm` | Save the summary and suspend the user frame. For an autonomous task, complete its frame. The LTM variant also saves reusable memory. |

The prompt asks the agent to send the answer and request completion in the
same batch when the work is done. The frame engine applies the requested
transition if the loop recorded no error. A tool can report failure as text
without setting that error. Sending a reply and releasing focus are independent.

When a user task pauses, blocks or finishes a request, `completed-summary`
holds the latest saved state. Clearing results preserves this summary.
The frame's `status` determines whether it is complete.

Suspended and blocked frames stay in active space. A matching message
restores the same frame by ID and refreshes its recency. Independent work
gets a separate frame. When the hot cache is free, autonomous work can resume.

Omega uses a soft limit of five open user frames per instance. When a
user frame releases the hot cache and the count exceeds five, Omega moves
the least recently used eligible frame to completed space. Only frames
suspended by a completion call qualify. Running, explicitly paused and blocked tasks can
exceed the limit. Autonomous tasks do not count toward the limit.

Retirement saves the title in the frame index. The router sees only the
latest 25 eligible retired titles. Older titles remain in the index.
When the router selects a retired task for a revision or continuation,
Omega moves the same frame back to active space with its summary, results
and history. The usual limit applies again when it releases focus.

A question about a retired result gets a separate frame. Its `SourceTask`
reference records the original frame ID, title, `completed-summary` and
revision. The revision counts all events for that frame, including pruned
events. The question keeps its own goal and summary. Clearing the question's
results preserves the reference.

Frames and titles live in the current process. Restarting does not
reconstruct them.

## Reading earlier results

For user tasks, Omega includes the newest complete results that fit in
2,400 characters. The task summary and the `SourceTask` reference stay
visible outside this allowance. The frame retains the full list.

`show-results(scope, position)` reads a page without switching frames.
Use `current` for the focused task or `source` for the linked revision of a
retired task. If the source reopens, the question keeps its original summary
and `source` stops returning results, even after the task retires again.
Results start at 1, oldest first.

- `show-results current 1` reads from the first saved result.
- `show-results source 3` reads from the third result of the linked task.

Call the tool alone. If more data remains, use the returned position to
continue, including within a single large result. Clearing the frame's
results resets the numbering.

## Configuration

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
