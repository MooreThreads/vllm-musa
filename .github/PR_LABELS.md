# Pull request labels

Use leading bracket tags or start the title with a keyword. Matching ignores
case. Multiple labels can apply, e.g. `[MUSA][Perf] Fix slow decode` gets
both `perf` and `bug`.

| Label | Title keywords or tags | Changed paths |
| --- | --- | --- |
| perf | perf, performance, optimize, `feat(perf):` | |
| bug | fix, fixes, bug, bugfix | |
| enhancement | feat, feature, support | |
| high priority | `[P0]` or `[High Priority]` for OWNER or MEMBER authors only | |
| documentation | doc, docs | docs/, README.md, README_CN.md |
| ci | ci | .github/ |
| kernel | | csrc/, vllm_musa/{kernels,jit_kernel,deepseek_v4_jit}/ |
| patches | | vllm_musa/patches/ |
| dependencies | | requirements/ |

[The workflow](workflows/pr-labels.yml) runs on open, reopen, title change,
push and ready for review. It adds labels without removing existing ones.
If the scope changes, remove obsolete labels manually after updating the PR.
Maintainers can assign priority manually to any PR.
