(= (register-context-frame-skills)
   (progn
     (add-skill new-frame "Queue an additional independent user request in the current conversation. Give a one-line description." (description))
     (add-skill new-autonomous-frame "Create a low-priority frame for pursuing autonomous goals" (description))
     (add-skill switch-mode "Toggle Fast/Slow root mode without interrupting the current task" ())
     (add-skill switch-frame "Focus another runnable frame from the visible index. Call alone and wait for its context." (frameID))
     (add-skill send_probe "Extend Slow-mode processing time" ())
     (add-skill show-root-frame "Inspect root frame" ())
     (add-skill show-current-frame "Inspect current frame" ())
     (add-skill show-frame-index "Inspect visible frame IDs and statuses" ())
     (add-skill show-active-framespace "Inspect visible open frames" ())
     (add-skill show-completed-framespace "Inspect visible completed frames" ())
     (add-skill show-results "Read saved results. Scope is current or source (linked retired task). Use a result number from 1 or the returned continuation. Call alone." (scope position))
     (add-skill ctx-add-hypothesis "Record a hypothesis in current frame" (hypothesis_id hypothesis))
     (add-skill ctx-add-result "Record a result in current frame" (variant metrics))
     (add-skill suspend-task "Protect explicitly paused, unfinished work. Save the agreed state and next step." (summary))
     (add-skill block-task "Wait for a missing input. Save current agreed state and what is needed." (summary))
     (add-skill complete-goals-stm "Save a served request for follow-up, or finish an autonomous task." (summary))
     (add-skill complete-goals-ltm "Also store the reusable result in long-term memory." (summary))
     (add-skill clear-frame-junk "Clear transient frame hypotheses and results" (summary))
     ()))

;; Skills for frame management
(= (contextFramesSkills)
      ("CONTEXT_FRAME_MANAGEMENT_SKILLS:"
       "- Queue additional user work: new-frame description" (newline)
       "- Create low-priority Slow autonomous frame: new-autonomous-frame description" (newline)
       "- Toggle Fast/Slow root mode: switch-mode" (newline)
       "- Focus a visible Active frame in the current mode: switch-frame frameID" (newline)
       "- Extend Slow-mode processing time without going into sleep: send_probe" (newline)
       "- Inspect root/current frame: show-root-frame | show-current-frame" (newline)
       "- Inspect frame spaces: show-frame-index | show-active-framespace | show-completed-framespace" (newline)
       "- Read saved results: show-results current|source position (start at 1, follow MORE RESULTS)" (newline)
       "- Record hypothesis: ctx-add-hypothesis id hypothesis" (newline)
       "- Record result: ctx-add-result variant metrics" (newline)
       "- Pause unfinished work or wait for input: suspend-task summary | block-task summary" (newline)
       "- Finish a request or autonomous goal: complete-goals-stm summary | complete-goals-ltm summary" (newline)
       "- Clear transient frame data: clear-frame-junk summary"))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; User-facing / skill-friendly helpers
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(= (new-frame $description)
   (once (task-queue-user-frame $description)))

(= (new-autonomous-frame $description)
   (if (or (cfv2-has-current-frame) (!= (task-runnable-refs) ()))
       CURRENT-TASK-STILL-OPEN
       (cfv2-create-autonomous-frame $description 0.5 Slow)))

(= (switch-frame $frameID)
   (task-request-switch $frameID))

(= (show-root-frame)
   (cfv2-root-frame))

(= (show-current-frame)
   (cfv2-current-frame))

(= (show-frame-index)
   (task-visible (cfv2FrameIndexSpace)))

(= (show-active-framespace)
   (task-visible (cfv2ActiveFrameSpace)))

(= (show-completed-framespace)
   (task-visible (cfv2CompletedFrameSpace)))

(= (show-results $scope $position)
   (let ($link $entries) (cfv2-split-results (get-state &cfv2-current-results))
      (case $scope (
         ("current" (cfv2-result-page $entries $scope $position))
         ("source"
            (case (collapse
               (let* ((((SourceTask (frameID $id) $_ $_ (revision $revision))) $link)
                      (True (== $revision (task-source-revision $id)))
                      (($_ $saved) (cfv2-split-results (task-retired-field $id results))))
                  $saved)) (
               (($saved) (cfv2-result-page $saved $scope $position))
               ($_ (Error () "The source task is unavailable or has changed.")))))
         ($_ (Error () "Scope must be current or source."))))))

(= (cfv2-result-page $entries $scope $position)
   (case (py-call (frame_helpers.cfv2_result_page
                    (map-atom $entries $entry (swrite $entry))
                    $scope $position (min (maxFeedback) (cfv2ResultPageLimit)))) (
      ((error $reason) (Error () $reason))
      ($page $page))))

(= (switch-mode)
   (cfv2-switch-mode))

(= (send_probe) (progn (change-state! &loops 25) ("ALIVE PROBE SENT")))

(= (ctx-add-hypothesis $id $hypothesis)
   (cfv2-add-hypothesis $id $hypothesis))

(= (ctx-add-result $variant $metrics)
   (cfv2-add-result $variant $metrics))

(= (ctx-set-certified-method $description $parameters $evalProtocol $hash)
   (cfv2-set-certified-method $description $parameters $evalProtocol $hash))

(= (ctx-add-deliverable $artifact)
   (cfv2-add-deliverable $artifact))

(= (complete-goals-stm $summary)
   (task-request-transition STM $summary))

(= (complete-goals-ltm $summary)
   (task-request-transition LTM $summary))

(= (clear-frame-junk $summary)
   (once (cfv2-clear-current-frame-junk $summary)))

(= (suspend-task $summary)
   (task-request-transition Suspended $summary))

(= (block-task $summary)
   (task-request-transition Blocked $summary))
