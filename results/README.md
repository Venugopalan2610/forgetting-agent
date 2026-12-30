# Run outputs (summaries)

Copied on 1 January 2027 from the RunPod volume the runs wrote to. Only files under
300 kB were kept (586 files, about 12 MB): logs, scores, checks, plans, the Phase 1 analysis and the
`SHA256SUMS` files. Left out: LoRA weights (`*.pt`), the nightly training sets, the curated day-0 training
data, and the full play logs (1-110 MB each). Every secret in these files is synthetic.

| Folder | What it is |
|---|---|
| `gate/`, `correction/`, `regate/` | Day-0 agent gate runs (Amendments 5-7) |
| `firstpod/`, `stage2/`, `stage2_note1/`, `notepod/` | Phase 0 determinism and pipeline checks (Amendment 8) |
| `phase1/` | The 21 Phase 1 pulse-chase runs: per-run plans and scores |
| `phase1_analysis/` | Law comparison and the frozen Phase 1 law (same as `frozen/`) |
| `pilot/` | Phase 2 pilot 1 (commit 26dc2ae), including `exp0/pilot_checks.json` |
| `pilot2/` | Phase 2 pilot 2 (commit 48f35a8), nights 1-2 and the fp32 night |

The `SHA256SUMS` files also list the hashes of the files that were left out.
