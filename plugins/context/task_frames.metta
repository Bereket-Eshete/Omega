;; Admission uses the index. Only the selected task enters the agent prompt.
(= (task-open-frames)
   (collapse
      (let* (($frameRefs (cfv2FrameIndexSpace))
             ((FrameRef (frameID $frameID) $_ (space Active) (source UserDirective)
                        $_ (status $status) $_ $_ $_ $_ $_ $_)
                (superpose $frameRefs))
             (True (is-member $status (Active Suspended Blocked))))
         ($frameID $status))))

;; Retirement moves the title from the open task list into the frame index.
(= (task-retired-frames)
   (collapse
      (let* (($frameRefs (cfv2FrameIndexSpace))
             ((FrameRef (frameID $frameID) $_ (space Completed) (source UserDirective)
                        $_ (status Completed) (frame-mode Fast) $_ $_ $_ $_ (task-title $title))
                (superpose $frameRefs))
             (True (!= $title ())))
         ($frameID $title))))

(= (task-source-revision $frameID)
   (+ (size-atom (cfv2-get-frame-events $frameID ()))
      (cfv2-prune-count (cfv2-get-frame-prune-record $frameID))))

(= (task-admit $message)
   (let $router (get-state &task-router)
      (case (py-call (.route $router $message (task-open-frames)
                             (maxOutputToken) (reasoningMode) (task-retired-frames))) (
         ((clarify $question $_) (task-inform $router $message TaskClarification $question))
         ((failed $notice $_) (task-inform $router $message TaskRoutingFailed $notice))
         ((create $title $instruction) (task-create $title $instruction ()))
         ((create_from ($title $sourceID $sourceTitle) $instruction)
            (case (collapse (task-retired-field $sourceID completed-summary)) (
               (($summary)
                  (task-create $title $instruction
                     ((SourceTask (frameID $sourceID) (task-title $sourceTitle)
                                  (completed-summary $summary) (revision (task-source-revision $sourceID))))))
               ($_ (task-inform $router $message TaskRoutingFailed "The selected task is unavailable.")))))
         ((reopen ($frameID $title) $instruction) (task-reopen $frameID $title $instruction))
         ((reuse $frameID $instruction) (task-focus $frameID "" $instruction))))))

(= (task-create $title $instruction $initialResults)
   (let (NewframeID $frameID) (cfv2-create-frame-from-user-message $instruction $initialResults)
      (task-focus $frameID $title $instruction)))

(= (task-inform $router $message $kind $text)
   (progn
      (change-state! &error ())
      (if (py-call (.inform $router $text))
          (addToHistory $message (($kind $text)) True)
          (addToHistory $message (DeliveryFailed $kind) True))
      (ContextHandled)))

;; A worker can queue another user request without changing focus.
(= (task-queue-user-frame $description)
   (let* (($router (get-state &task-router))
          ($currentFrameID (cfv2-root-current-frame-id)))
      (if (py-call (.can_create $router $currentFrameID $description))
          (let (NewframeID $frameID) (cfv2-create-frame-from-user-message $description)
             (progn
                (py-call (.attach $router $frameID $description))
                (NewframeID $frameID)))
          (Error () "Provide a description during a user task."))))

;; User tasks and autonomous work have separate frame lists.
(= (task-visible $records)
   (let $source (if (== (get-state &cfv2-current-source) UserDirective) UserDirective AgentDirective)
      (filter-atom $records $record (is-member (source $source) $record))))

(= (task-runnable-refs)
   (if (== (cfv2FrameIndexSpace) ()) () (cfv2-frame-refs-by-status Active)))

;; Only an incoming message can resume suspended, blocked or retired work.
(= (task-request-switch $requestedFrameID)
   (let $matches
      (collapse
         (let* (($frameRefs (task-visible (task-runnable-refs)))
                ((FrameRef (frameID $frameID) $_ (space Active) $_ $_ (status Active)
                           (frame-mode $mode) $_ $_ $_ $_ $_) (superpose $frameRefs))
                (True (== $mode (cfv2-root-mode)))
                (True (py-call (operator.eq $frameID $requestedFrameID))))
            $frameID))
      (case $matches (
         (($frameID) (task-request-transition Switch $frameID))
         ($_ (Error () "Choose a visible Active frame in the current mode."))))))

;; Each task owns its outstanding tool call/response pair across interruptions.
(= (task-save-feedback)
   (progn
      (if (cfv2-has-current-frame)
          (change-state! &task-feedback
              (cons ((cfv2-root-current-frame-id) (messagesGet) (get-state &lastresults)
                     (get-state &lastsend) (get-state &task-instruction))
                    (get-state &task-feedback))) ())
      (messagesClear)
      (change-state! &lastresults "")))

(= (task-restore-feedback)
   (let* (($frameID (cfv2-root-current-frame-id))
          ($saved (get-state &task-feedback))
          ($feedback (filter-atom $saved $entry (== (car-atom $entry) $frameID)))
          ($remaining (filter-atom $saved $entry (!= (car-atom $entry) $frameID))))
      (progn
         (change-state! &task-feedback $remaining)
         (case $feedback (
            ((($_ $messages $results $lastSend $instruction))
               (progn
                  (change-state! &task-instruction $instruction)
                  (change-state! &messages_all $messages)
                  (change-state! &lastsend $lastSend)
                  (change-state! &lastresults $results)))
            ($_ (progn
               (change-state! &task-instruction "")
               (change-state! &lastsend ""))))))))

;; Loading a saved copy over the live frame would discard recent work.
(= (task-load-frame $frameID)
   (if (!= $frameID (cfv2-root-current-frame-id))
       (progn (task-save-feedback) (cfv2-load-frame $frameID) (task-restore-feedback)) ()))

(= (task-focus $frameID $newTitle $message)
   (progn
      (cfv2-set-root-mode Fast)
      (task-load-frame $frameID)
      ;; New frames already hold their full directive in deliverables. A correction
      ;; must survive tool calls even when its history event has been shortened.
      (change-state! &lastsend "")
      (if (!= (get-state &cfv2-current-status) Active) (task-set-status Active) ())
      (py-call (.attach (get-state &task-router) $frameID $newTitle))
      (if (!= $newTitle "") $message (task-append-instruction $message))))

(= (task-append-instruction $message)
   (let $previous (get-state &task-instruction)
      (progn
         (cfv2-record-message-for-current-frame $message)
         (change-state! &task-instruction
            (if (== $previous "") $message
                (strings-concat ($previous (newline) $message))))
         (get-state &task-instruction))))

;; Validate the stored frame before interrupting the current task.
(= (task-retired-snapshot $frameID)
   (let* (($frame (cfv2-get-frame $frameID &cfv2-completed-framespace))
          (True (is-member (source UserDirective) $frame))
          (True (is-member (status Completed) $frame))
          (True (is-member (frame-mode Fast) $frame)))
      $frame))

;; Read one field without loading the retired frame into the hot cache.
(= (task-retired-field $frameID $field)
   (let* (($snapshot (task-retired-snapshot $frameID))
          (($field $value) (superpose $snapshot)))
      $value))

(= (task-reopen $frameID $title $message)
   (case (collapse (task-retired-snapshot $frameID)) (
      (($snapshot) (progn
         (cfv2-set-root-mode Fast)
         (task-save-feedback)
         (cfv2-load-snapshot $snapshot)
         (task-restore-feedback)
         (change-state! &cfv2-current-completed-timestamp ())
         (cfv2-update-current-history-summary FrameReopened NewUserRequest)
         (task-set-status Active)
         (change-state! &cfv2-completed-framespace (cfv2-remove-frame $frameID &cfv2-completed-framespace))
         (py-call (.attach (get-state &task-router) $frameID $title))
         (task-append-instruction $message)))
      ($_ (task-inform (get-state &task-router) $message TaskRoutingFailed "The selected task is unavailable.")))))

;; User work always runs first. Suspended and blocked frames are indexed but
;; never selected. Leave a manual mode selection alone until there is work.
(= (task-schedule)
   (if (or (cfv2-has-current-frame) (== (task-runnable-refs) ())) ()
       (progn
          (cfv2-set-root-mode Fast)
          (cfv2-select-next-frame)
          (if (cfv2-has-current-frame) ()
              (progn (cfv2-set-root-mode Slow) (cfv2-select-next-frame)))
          (if (cfv2-has-current-frame) (task-restore-feedback) ()))))

(= (task-set-status $status)
   (let* (($frameID (cfv2-root-current-frame-id))
          ($_ (cfv2-set-goal-status $status))
          ($_ (change-state! &cfv2-current-status $status))
          ($_ (cfv2-touch-current-frame))
          ($frame (cfv2-current-frame)))
      (progn
         (cfv2-add-and-remove $frameID $frame &cfv2-active-framespace)
         (cfv2-add-and-remove $frameID
                              (cfv2-make-frame-ref-from-current $frameID &cfv2-active-framespace)
                              &cfv2-frame-indexspace))))

;; Apply the transition only after the originating batch has finished. Neither
;; send nor completion can redirect a later result into another task.
(= (task-request-transition $state $summary)
   (if (not (cfv2-has-current-frame)) (Error () "No focused task.")
       (if (and (== (get-state &cfv2-current-source) AgentDirective)
                (is-member $state (Suspended Blocked)))
           (Error () "Only user tasks can wait for user input.")
           (if (== (get-state &task-transition) ())
               (progn
                  (change-state! &task-transition ($state $summary))
                  (BatchResult))
               (progn (change-state! &task-transition Conflict)
                      (Error () "Choose one task state per turn."))))))

(= (task-batch-memory $frameID $summary $commands $results)
   (let* (($kind (if (== (get-state &cfv2-current-source) AgentDirective)
                     CompletedFrame TaskCheckpoint))
          ($batch (cfv2-make-frame-event $frameID (cfv2-history-event-type CommandBatch)
                     (append $commands $results)))
          ($history (cfv2-compact-frame-history
                       (append (cfv2-get-frame-events $frameID ()) ($batch))
                       (cfv2-prune-summary (cfv2-get-frame-prune-record $frameID))
                       (cfv2LastResultsLimit))))
      (cfv2-frame-memory $kind LTM $summary $history)))

(= (task-prepare-transition $transition $frameID $commands $results)
   (if (or (!= (get-state &error) ()) (== $transition Conflict))
       "Task transition not applied because a tool failed. Resolve the error and retry without repeating a successful send."
       (if (!= $frameID (cfv2-root-current-frame-id))
           (Error () "The focused task changed. Check the current task before retrying.")
           (case $transition (
              ((Switch $_)
                 (if (== (size-atom $commands) 1) Accepted
                     (Error () "Call switch-frame alone. Focus is unchanged.")))
              ((LTM $summary)
                 (case (catch (remember (once (task-batch-memory $frameID $summary $commands $results)))) (
                    (REMEMBER-SUCCESS Accepted)
                    ($_ (Error () "Could not save to long-term memory. Retry completion without repeating a successful send.")))))
              ($_ Accepted))))))

(= (task-resolve-batch $frameID $commands $results)
   (let $transition (get-state &task-transition)
      (case (task-prepare-transition $transition $frameID $commands $results) (
         (Accepted (progn
            (change-state! &task-transition (Accepted $transition))
            "Task transition accepted."))
         ($failure (progn (change-state! &task-transition ()) $failure))))))

;; The cache is free after pausing a user task and before scheduling more work.
;; Retirement stores the frame without declaring the underlying goal satisfied.
(= (task-retire $frameID)
   (if (is-member ($frameID Suspended) (task-open-frames))
       (let* (($_ (cfv2-set-root-mode Fast))
              ($_ (cfv2-load-frame $frameID))
              ($summary (get-state &cfv2-current-completed-summary))
              ($title (swrite (py-call (.title (get-state &task-router) $frameID))))
              (FRAME-COMPLETED-STORED-STM (cfv2-store-stm $summary $title)))
          (py-call (.finish (get-state &task-router) $frameID)))
       ()))

;; Completion closes autonomous work. User frames stay available for follow-up.
(= (task-release-focus $frameID $reason $summary)
   (if (== (get-state &cfv2-current-source) AgentDirective)
       (if (== $reason STM)
           (cfv2-complete-current-frame-to-stm $summary)
           (cfv2-close-ltm-frame $summary))
       (progn
          (change-state! &cfv2-current-completed-summary $summary)
          (task-set-status (if (== $reason Blocked) Blocked Suspended))
          (cfv2-clear-current-frame-cache)
          (case (py-call (.release (get-state &task-router) $frameID $reason)) (
             (($retiredFrameID) (task-retire $retiredFrameID))
             ($_ ()))))))

(= (task-apply-transition $requestFrameID)
   (let* (($transition (get-state &task-transition))
          ($_ (change-state! &task-transition ())))
      (progn
         (case $transition (
            ((Accepted (Switch $targetFrameID)) (task-load-frame $targetFrameID))
            ((Accepted ($reason $summary))
               (progn
                  (task-release-focus $requestFrameID $reason $summary)
                  (messagesClear)
                  (change-state! &lastresults "")
                  (change-state! &task-instruction "")
                  ;; Completion may already have selected the next frame.
                  (if (cfv2-has-current-frame)
                      (task-restore-feedback)
                      (cfv2-set-root-mode Slow))))
            ($_ ())))
         (task-schedule))))
