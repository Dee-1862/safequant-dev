# Rerun log (gh200)

Tasks rerun after a crash. Each task ran to completion at most once.

| Date | Task | First attempt | Reason |
|---|---|---|---|
| 2026-11-23 05:01:17 | t1_probe_mistral_gptq4 | job 3662221 node gh143 gpu 0 start 2026-11-23 04:32:35; killed (job 3662221 ended) | killed at the job time limit while still loading the FP model (no output written; slow model loads during that job) |
