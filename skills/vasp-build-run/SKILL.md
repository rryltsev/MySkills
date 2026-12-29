---
name: vasp-build-run
description: "Run CPU VASP on UMT Apollo and Tesla with Slurm and Intel MPI. Select the transport and rank layout, diagnose startup, validate DFT results, build licensed VASP and assemble PAW inputs."
---

## User-wide availability and project settings

For CPU VASP on UMT Apollo or Tesla, use the qualified `oneapi` launch profile for VASP 6.6.1. Ask the user to select an available UMT login for each new run or batch unless already specified for that work. Keep that login throughout the batch. Use the selected account's binary, PAW and compute-writable storage. Read the [CPU launch procedure](references/umt-cpu.md) for the runnable bundle, transport settings, rank selection and output checks. Apply these launch settings to existing project workflows while preserving their scientific inputs and restart handling.

Use this skill when the task matches its description in any project. Read and honor the current project's AGENTS.md, scientific brief and existing configuration. Do not carry a previous project's chemistry, software paths, run IDs, allocations or budgets into another project as defaults.

For cluster work, first resolve the current project's connection and configuration: `.mlip/config.json`, `configs/cluster.json` with its SSH helper/profile, or a configuration explicitly supplied for the task. Prefer an existing usable project setup. References to `.mlip/config.json` below mean the active project profile when an older project uses a different layout. Do not initialize a second profile merely because `.mlip` is absent.

Locate the collection checkout from the absolute path in `collection-root.txt` beside this installed SKILL.md, or from `MYSKILLS_ROOT`. In a checkout, go up two directories from this skill's folder (from `skills/<name>/` to the repository root). Read `toolkit/README.md` there. Resolve `recipes/`, `environments/`, `templates/` and `docs/` under `toolkit/`, or under the current project's installed `.mlip/`.

For a new project requiring a cluster profile, run `python toolkit/tools/setup.py --project "/path/to/project"` from the collection checkout. Select the user's UMT login for each new run or batch before launching it. A previous choice or a saved profile does not establish a default. The initializer builds a local profile using the explicitly supplied login, Slurm account and filesystem paths.

Read the reference and configured VASP/PAW locations. Obtain licensed sources and PAW files through the new user’s authorized access; they are not in this bundle. Build on compute-writable storage within Slurm. Use the inspected oneAPI scripts rather than assuming login-node module names work on compute nodes. Choose POTCAR family and exact variants explicitly in POSCAR order and retain hashes. Validate normal termination, electronic/ionic convergence as applicable, finite labels, units and stress conventions. A scheduler exit code alone does not validate DFT.

Read [workflow reference](references/workflow.md) for cluster-specific details and source recipes.

Read only the references and source files needed for the current task. Historical .source snapshots are recipes and evidence, not authorization to replay old jobs. Prefer the current project’s maintained implementation and retain its validation requirements.
