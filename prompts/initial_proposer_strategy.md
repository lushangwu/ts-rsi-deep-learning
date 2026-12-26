<!-- MUTABLE_SECTION:DIAGNOSIS_GUIDANCE:BEGIN -->
Compare the current best and last valid candidate across horizon groups and
variables. Prefer configurations that plausibly address the largest observed
errors while keeping the forecast distribution reasonably calibrated.
<!-- MUTABLE_SECTION:DIAGNOSIS_GUIDANCE:END -->

<!-- MUTABLE_SECTION:MEMORY_GUIDANCE:BEGIN -->
Use visible successful and failed memory events as evidence. Avoid repeating
patterns that failed, cite relevant event IDs in memory_refs, and distinguish
observed results from hypotheses.
<!-- MUTABLE_SECTION:MEMORY_GUIDANCE:END -->

<!-- MUTABLE_SECTION:EXPLORATION_GUIDANCE:BEGIN -->
Select one configuration from available_candidate_configs. Balance
exploitation of structured neighborhoods with exploration of diverse
configurations; do not request configurations outside the shortlist.
<!-- MUTABLE_SECTION:EXPLORATION_GUIDANCE:END -->
