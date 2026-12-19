(= (contextFrame) (empty))

(= (contextPluginDirectory)
   (joinPath ((projectRootDirectory) "plugins" "context")))

!(import! &plugin-context (joinPath ((contextPluginDirectory) "contextframe")))
!(import! &plugin-context (joinPath ((contextPluginDirectory) "contextframeskill")))

(= (loadOmegaPlugin)
   (progn
     (configure contextFrame disabled)
     (if (== (contextFrame) enabled)
         (progn
           ; Unlike import!, py-call propagates dependency errors to stop startup.
           (py-call (importlib.import_module "frame_helpers"))
           (py-call (importlib.import_module "frame_relation"))
           (initContextFrame)
           (register-context-frame-skills)
           (add-prompt-extension context-frame-skills
             (once (py-str ("CONTEXT_FRAME_SKILLS: " (contextFramesSkills)))))
           (set-context-provider context-frame-provider)
           (log INFO "context-plugin" "Context frames are enabled"))
         (log INFO "context-plugin" "Context frames are disabled"))))

(= (context-frame-provider (Input $message $isNew))
   (progn
      (if $isNew (ctx-ingest-user-message $message) ())
      (if (not (ctx-has-active-goals)) (ctx-maintain-frame) ())
      ; Admission can leave a different frame (and chat) in focus.
      (if $isNew
          (if (and (cfv2-has-current-frame)
                   (== (cfv2-root-current-frame-id) (get-state &cfv2-last-admitted-frame-id)))
              $message
              "NEW_INPUT_HAS_BEEN_ADMITTED_AS_ACTIVE_FRAME. Continue current frame or switch-frame to a higher-priority admitted frame if appropriate.")
          (if (cfv2-has-current-frame)
              "NO NEW USER INPUT. Continue only if the context frame contains an active useful goal or select relevant frame from the active space."
              "NO NEW USER INPUT. No active frame. Consider switching your mode to pursue frames registered with mode = Slow or create a new autonomous goal."))))

(= (context-frame-provider Prompt)
   (py-str ("RUNTIME-PROMPT: " (getContextFramePrompt) (newline)
            "LOOPS_REMAINING: " (get-state &loops) (newline)
            "CURRENT_CONTEXT_FRAME_S_EXPR: " (contextFrameForPrompt))))

(= (context-frame-provider BeforeRequest)
   (let $frameID (cfv2-root-current-frame-id)
     (progn
       (change-state! &cfv2-request-frame-id $frameID)
       $frameID)))

(= (context-frame-provider (AfterTools $frameID $commands $results))
   (progn
     (if (and (!= $frameID ()) (== $frameID (get-state &cfv2-request-frame-id)))
         (let ($pending $answers)
              (py-call (frame_helpers.cfv2_observe_replies $frameID $results
                 (get-state &cfv2-previous-reply) (get-state &cfv2-answers) (commchannel)))
            (progn
              (change-state! &cfv2-previous-reply $pending)
              (change-state! &cfv2-answers $answers)))
         (change-state! &cfv2-previous-reply ()))
     (change-state! &cfv2-request-frame-id NoRequest)
     (ctx-record-command-batch-for-frame $frameID $commands $results)
     (ctx-maintain-frame)
     ()))

(= (context-frame-provider Idle)
   (if (== (get-state &cfv2-root-mode) Fast) (switch-mode) ()))

(= (getContextFramePrompt)
   (let $path (joinPath ((contextPluginDirectory) "prompt_context_frame.txt"))
     (if (exists-file $path)
         (read-file $path)
         "")))
