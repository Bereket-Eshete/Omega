!(import! &self ./tests/lib/utils)
!(import! &self ../src/helper.py)
!(import! &self ../src/plugin.py)
!(py-call (plugin.addLocationToPath "{REPO}"))
!(import! &self ../src/config.py)
!(import! &self ../src/providers.py)
!(import! &self ../providers/lib_llm_ext.py)
!(import! &self ./lib/frame_tools.py)
!(py-call (frame_tools.prepare_prompt_renderer))
!(import! &self (library lib_llm))
!(import! &self ../src/utils)
!(import! &self ../src/config)
!(import! &self ../src/logger.py)
!(import! &self ../src/log)
!(import! &self ../src/plugin)
!(import! &self ../src/skills)
!(import! &self ../src/context_provider)
!(import! &self ../src/loop)

(= (command-line) ("config=./tests/res/src_config_empty.yaml" "contextFrame=enabled"))
(= (getHistory) "ordinary conversation history")
(= (getPrompt $provider) "test prompt")
(= (maxFeedback) (empty))

(= (load-context-plugin-test)
   (let $location (joinPath ((projectRootDirectory) "plugins" "context"))
     (loadPlugin (quote (metta "context" $location)))))

(= (reset-context-plugin-test)
   (progn
     (collapse (match &self (dynamic-skill $name $_)
       (if (py-call (frame_tools.is_frame_tool $name))
           (remove-skill $name)
           ())))
     (remove-prompt-extension context-frame-skills)
     (collapse (match &plugin-context (= $head $body)
       (remove-atom &plugin-context (= $head $body))))
     (collapse (match &self (= (contextFrame) $value)
       (remove-atom &self (= (contextFrame) $value))))
     (collapse (match &self (= (command-line) $args)
       (remove-atom &self (= (command-line) $args))))))

; Frames enabled: tools, prompts and lifecycle events.
!(initConfig)
!(configure maxOutputToken 6000)
!(configure wakeupInterval 600)
!(initContext)
!(change-state! &loops 2)
!(test (load-context-plugin-test) ())
!(test (py-call (frame_tools.has_all_frame_tools (py-call (providers.getTools (getSkills))))) True)
!(test (> (string_length (getContextFramePrompt)) 0) True)
!(test (contains-text (once (context-event Prompt)) "ordinary conversation history") False)

; Exercise admission, the Python bridge and the resulting prompt with no retrieval hits.
(= (commchannel) telegram)
(= (embeddingprovider) Local)
(= (test-resume-current)
   (cfv2-compose-relations Probe
      (Frame (frameID Probe) (source UserDirective) (status Active)
         (deliverables ("[51] [2] Lea: Keep going.")))))
!(let $stub (py-call (frame_tools.offline_frame_search))
   (progn
     (change-state! &cfv2-root-mode Fast)
     (once (new-frame (string-safe (repr "[51] [1] Lea: Sketch a garden."))))
     (once (cfv2-load-frame (get-state &cfv2-last-admitted-frame-id)))
     (test (contains-text (repr (test-resume-current)) "ContinuationOf") True)
     (change-state! &cfv2-relational-space
        ((Relation (FrameID-1 Probe) (FrameID-2 (cfv2-root-current-frame-id))
            (Class RelatedButSeparate) (Reason "isolated") (Confidence 1.0))))
     (test (test-resume-current) ())
     (once (new-frame (string-safe (repr "[51] [2] Lea: Keep going."))))
     (py-call (.stop $stub))
     (test (contains-text (repr (get-state &cfv2-relational-space)) "ContinuationOf") True)
     (once (cfv2-load-frame (get-state &cfv2-last-admitted-frame-id)))
     (test (contains-text (repr (cfv2-related-frames-for-prompt)) "Sketch a garden") True)
     (cfv2-init-context-frames)))

; Python channel strings reach repr without the quotes around a MeTTa literal.
(= (test-admit-message $text)
   (once (context-event (Input (string-safe (repr $text)) True))))

(= (test-focus-telegram $chat $id $text)
   (progn
      (test-admit-message (py-call (frame_tools.telegram_message $chat $id $text)))
      (once (switch-frame (get-state &cfv2-last-admitted-frame-id)))))

; Only the candidate is retrieved. A rival's live claim must still count.
(= (test-plan $text $entry)
   (progn
      (test-admit-message $text)
      (once (switch-frame (get-state &cfv2-last-admitted-frame-id)))
      (if (== $entry ()) ()
          (let ($key $value) $entry (once (ctx-add-result $key $value))))
      (cfv2-root-current-frame-id)))

(= (test-composition-case ($id $plan $rival $entry $text $relation $level))
   (let* (($_ (cfv2-init-context-frames))
          ($other (if (== $rival ()) () (test-plan $rival $entry)))
          ($candidate (test-plan $plan $entry))
          ($search (py-call (frame_tools.offline_frame_search $candidate)))
          ($_ (test-admit-message $text))
          ($_ (py-call (.stop $search)))
          ($query (get-state &cfv2-last-admitted-frame-id))
          ($focus (cfv2-root-current-frame-id))
          ($active (cfv2ActiveFrameSpace))
          ($edges (get-state &cfv2-relational-space))
          ($_ (once (switch-frame $query)))
          ($outcome (py-call (frame_tools.composition_outcome
             $candidate $other $query $focus $active $edges
             (cfv2-related-frames-for-prompt) $relation $level))))
      (test (Case $id (cfv2-root-current-frame-id) $outcome) (Case $id $query True))))

!(let* (($cases (py-call (frame_tools.composition_cases)))
        ($stub (py-call (frame_tools.offline_frame_search)))
        ($runs (collapse (let $case (superpose $cases) (once (test-composition-case $case))))))
   (progn
      (py-call (.stop $stub))
      (cfv2-init-context-frames)
      (test (size-atom $runs) (size-atom $cases))))

; A numbered item must not hide a later producer's live results.
!(let* (($stub (py-call (frame_tools.offline_frame_search)))
        ($_ (test-focus-telegram 51 1 "Lea: Sketch a garden."))
        ($_ (once (ctx-add-result "output" "garden.svg")))
        ($_ (test-focus-telegram 51 2 "Lea: 1) Check schedule"))
        ($_ (test-focus-telegram 51 3 "Lea: Sketch another garden."))
        ($_ (once (ctx-add-result "output" "garden.svg")))
        ($_ (once (ctx-add-result "output" "map.svg")))
        ($_ (test-focus-telegram 51 4 "Lea: Revise garden.svg."))
        ($ambiguous (cfv2-related-frames-for-prompt))
        ($_ (test-focus-telegram 51 5 "Lea: Revise map.svg."))
        ($unique (cfv2-related-frames-for-prompt))
        ($_ (test-focus-telegram 66 1 "Fred: Revise map.svg."))
        ($otherChat (cfv2-related-frames-for-prompt)))
   (progn
     (py-call (.stop $stub))
     (cfv2-init-context-frames)
     (test $ambiguous ())
     (test (contains-text (repr $unique) "Sketch another garden") True)
     (test $otherChat ())))

; A completed producer's recorded output survives a focus change. A note is not a second producer.
!(let* (($stub (py-call (frame_tools.offline_frame_search)))
        ($_ (test-focus-telegram 51 1 "Lea: Export sign-in attempts for project Nimbus."))
        ($producer (cfv2-root-current-frame-id))
        ($_ (once (ctx-add-result "output" "access.ndjson")))
        ($_ (once (complete-goals-stm "Export complete")))
        ($_ (test-focus-telegram 51 2 "Lea: Inspect sign-in attempts for project Nimbus."))
        ($_ (once (ctx-add-result "note" "Read access.ndjson")))
        ($_ (test-focus-telegram 51 3 "Lea: For project Nimbus, a histogram of sign-in failures requires access.ndjson as input."))
        ($related (cfv2-related-frames-for-prompt)))
   (progn
     (py-call (.stop $stub))
     (cfv2-init-context-frames)
     (test (size-atom $related) 1)
     (test (contains-text (repr $related) $producer) True)
     (test (contains-text (repr $related) "DependsOn") True)
     (test (contains-text (repr $related) "context-level Dependency") True)))

; Tool descriptions alone cannot establish that two user frames share a chat.
!(let $stub (py-call (frame_tools.offline_frame_search))
   (progn
     (test-focus-telegram 51 1 "Lea: Prepare a drawing.")
     (once (new-frame "Sketch a garden"))
     (once (switch-frame (get-state &cfv2-last-admitted-frame-id)))
     (once (ctx-add-result "output" "garden.svg"))
     (test-focus-telegram 66 1 "Fred: Prepare a brochure.")
     (once (new-frame "Revise garden.svg"))
     (py-call (.stop $stub))
     (once (switch-frame (get-state &cfv2-last-admitted-frame-id)))
     (let $observed ((get-state &cfv2-relational-space) (cfv2-related-frames-for-prompt))
       (progn
         (cfv2-init-context-frames)
         (test $observed (() ()))))))

!(change-state! &cfv2-current-frame-id FrameOne)
!(test (collapse (cfv2-has-current-frame)) (True))
!(test (contains-text (once (context-event Prompt)) "FrameOne") True)
!(change-state! &cfv2-current-frame-id FrameTwo)
!(test (contains-text (once (context-event Prompt)) "FrameTwo") True)
!(test (contains-text (once (context-event Prompt)) "FrameOne") False)

!(configure provider Test)
!(configure memoryDirectory "/tmp")
!(configure maxFeedback 5000)
!(change-state! &lastresults "previous tool output")
!(test
   (let $prompt (once (getContext))
     (and (< (py-call (.index $prompt "CURRENT_CONTEXT_FRAME_S_EXPR:"))
             (py-call (.index $prompt "_newline_SKILLS:")))
          (and (< (py-call (.index $prompt "_newline_SKILLS:"))
                  (py-call (.index $prompt "_newline_CONTEXT_FRAME_SKILLS:")))
               (< (py-call (.index $prompt "_newline_SKILLS:"))
                  (py-call (.index $prompt "_newline_LAST_SKILL_USE_RESULTS:"))))))
   True)

!(test (contains-text (once (getContext)) "LOOPS_REMAINING: 2_newline_") True)
!(send_probe)
!(test (contains-text (once (getContext)) "LOOPS_REMAINING: 25_newline_") True)

; Completion can move focus before results are attached to the original frame.
!(change-state! &cfv2-current-frame-id FrameOne)
!(change-state! &test-request-context (context-event BeforeRequest))
!(change-state! &cfv2-current-frame-id FrameTwo)
!(context-event (AfterTools (get-state &test-request-context) (CompleteGoalsSTM) (FrameCompleted)))
!(test (not (== () (cfv2-get-frame-events FrameOne Execution))) True)
!(test (cfv2-get-frame-events FrameTwo Execution) ())

!(change-state! &cfv2-root-mode Fast)
!(context-event Idle)
!(test (get-state &cfv2-root-mode) Slow)

; Frames disabled: ordinary context and callback replacement.
!(reset-context-plugin-test)
(= (command-line) ("config=./tests/res/src_config_empty.yaml"))
!(initConfig)
!(initContext)

!(test (context-event (Input "actual user message" True)) "actual user message")
; The test runner collects all solutions; the agent loop uses the first prompt.
!(test (contains-text (once (context-event Prompt)) "ordinary conversation history") True)
!(test (contains-text (once (getContext)) "LOOPS_REMAINING:") False)
!(test (context-event BeforeRequest) ())
!(test (context-event (AfterTools () (send) (SUCCESS))) ())
!(test (context-event Idle) ())
!(test (py-call (frame_tools.has_no_frame_tools (collectTools))) True)

!(test (load-context-plugin-test) ())
!(test (context-event (Input "message after disabled plugin load" True)) "message after disabled plugin load")
!(test (contains-text (once (context-event Prompt)) "ordinary conversation history") True)
!(test (py-call (frame_tools.has_no_frame_tools (collectTools))) True)
!(test (contains-text (getPromptExtensions) "CONTEXT_FRAME_SKILLS:") False)

; Non-enabled values keep ordinary context without importing frame dependencies.
!(reset-context-plugin-test)
(= (command-line) ("config=./tests/res/src_config_empty.yaml" "contextFrame=unknown"))
!(initConfig)
!(initContext)
!(py-call (frame_tools.block_frame_backend_import))
!(test (load-context-plugin-test) ())
!(test (py-call (frame_tools.has_no_frame_tools (collectTools))) True)
!(test (contains-text (once (context-event Prompt)) "ordinary conversation history") True)
!(py-call (frame_tools.unblock_frame_backend_import))

(= (test-context-provider Prompt) "replacement context")
!(set-context-provider test-context-provider)
!(test (collapse (context-event Prompt)) ("replacement context"))

; A missing frame dependency must stop startup before tools are registered.
!(reset-context-plugin-test)
(= (command-line) ("config=./tests/res/src_config_empty.yaml" "contextFrame=enabled"))
!(initConfig)
!(initContext)
!(py-call (frame_tools.block_frame_backend_import))
!(change-state! &test-startup-continued False)
; Python exceptions are returned as opaque Prolog terms.
!(test
   (case (catch
           (progn
             (load-context-plugin-test)
             (change-state! &test-startup-continued True)))
     (((Error $type $_)
       (progn
         (translatePredicate (arg 1 $type $exceptionType))
         (translatePredicate (arg 2 $type $exception))
         (if (== $exceptionType ModuleNotFoundError)
             (== (py-call (getattr $exception "name")) frame_relation)
             False)))
      ($other False)))
   True)
!(test (get-state &test-startup-continued) False)
!(test (py-call (frame_tools.has_no_frame_tools (py-call (providers.getTools (getSkills))))) True)
!(py-call (frame_tools.unblock_frame_backend_import))
