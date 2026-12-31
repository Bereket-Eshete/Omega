(= (contextFrame) (empty))

(= (contextPluginDirectory)
   (joinPath ((projectRootDirectory) "plugins" "context")))

!(import! &plugin-context (joinPath ((contextPluginDirectory) "contextframe")))
!(import! &plugin-context (joinPath ((contextPluginDirectory) "task_frames")))
!(import! &plugin-context (joinPath ((contextPluginDirectory) "contextframeskill")))

(= (loadOmegaPlugin)
   (progn
     (configure contextFrame disabled)
     (if (== (contextFrame) enabled)
         (progn
           ; Unlike import!, py-call propagates dependency errors to stop startup.
           (py-call (importlib.import_module "frame_helpers"))
           (py-call (importlib.import_module "task_routing"))
           (change-state! &task-router (py-call (task_routing.TaskRouter)))
           (change-state! &task-feedback ())
           (change-state! &task-instruction "")
           (change-state! &task-transition ())
           (initContextFrame)
           (register-context-frame-skills)
           (add-prompt-extension context-frame-skills
             (once (py-str ("CONTEXT_FRAME_SKILLS: " (contextFramesSkills)))))
           (set-context-provider context-frame-provider)
           (log INFO "context-plugin" "Context frames are enabled"))
         (log INFO "context-plugin" "Context frames are disabled"))))

(= (context-frame-provider (Input $message $isNew))
   (if $isNew (once (task-admit $message))
       (progn
         (task-schedule)
         (case (get-state &cfv2-current-source) (
            (UserDirective
               (py-str ("NO NEW USER INPUT. Continue the current task. "
                        "Check previous tool results and avoid repeating a reply."
                        (newline) (get-state &task-instruction))))
            (AgentDirective "NO NEW USER INPUT. Continue the current autonomous task.")
            ($_ "NO NEW USER INPUT. No runnable task. Consider useful autonomous work."))))))

(= (context-frame-provider Prompt)
   (py-str ("RUNTIME-PROMPT: " (getContextFramePrompt) (newline)
            "LOOPS_REMAINING: " (get-state &loops) (newline)
            "CURRENT_CONTEXT_FRAME_S_EXPR: " (contextFrameForPrompt))))

(= (context-frame-provider BeforeRequest)
   (progn
      (change-state! &task-transition ())
      (change-state! &preserve-tool-errors True)
      (get-state &cfv2-current-frame-id)))

(= (context-frame-provider (ResolveBatch $frameID $commands $results))
   (task-resolve-batch $frameID $commands $results))

(= (context-frame-provider (AfterTools $frameID $commands $results))
   (progn
     (change-state! &preserve-tool-errors False)
     (ctx-record-command-batch-for-frame $frameID $commands $results)
     (once (task-apply-transition $frameID))
     ()))

(= (context-frame-provider Idle)
   (if (cfv2-has-current-frame) () (cfv2-set-root-mode Slow)))

(= (getContextFramePrompt)
   (let $path (joinPath ((contextPluginDirectory) "prompt_context_frame.txt"))
     (if (exists-file $path)
         (read-file $path)
         "")))
