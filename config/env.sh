#!/usr/bin/env bash
# EvoVisualHarness environment.  Source this from every launcher, worker and interactive shell:
#     source /path/to/EvoVisualHarness/config/env.sh
# Resolution order: (1) variables already exported by the caller win; (2) config/local.env supplies the site settings
# (endpoint, models, the key FILE, Python, Slurm); (3) the in-tree defaults below.  Nothing here may contain
# credentials: launchers source and log it.
_EVH_CFG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export EVH_ROOT="${EVH_ROOT:-$(cd "$_EVH_CFG/.." && pwd -P)}"

# --- site settings (config/local.env; see config/local.env.example) --------------------------------------------------
if [ -r "$EVH_ROOT/config/local.env" ]; then
  # shellcheck disable=SC1091
  source "$EVH_ROOT/config/local.env"
fi

# --- in-tree defaults ------------------------------------------------------------------------------------------------
export EVH_DEPS="${EVH_DEPS:-$EVH_ROOT/.deps}"                              # scripts/setup/setup_dataset.py clones here
export EVH_VISTA_ROOT="${EVH_VISTA_ROOT:-$EVH_DEPS/VISTA}"                  # pinned VISTA (BabyVision loader + baseline)
export EVH_BABYVISION_ROOT="${EVH_BABYVISION_ROOT:-$EVH_VISTA_ROOT/local/BabyVision}"   # pinned BabyVision checkout
export EVH_SKYDISCOVER_ROOT="${EVH_SKYDISCOVER_ROOT:-$EVH_DEPS/skydiscover}"   # seed programs of cp26 / heilbronn11
export EVH_DISCOVERY_ROOT="${EVH_DISCOVERY_ROOT:-$EVH_DEPS/discovery}"   # interpreter, pinned sources and cached data
                                                                         # of the externally scored discovery tasks;
                                                                         # job.sh snapshots src/, so this must not be
                                                                         # derived from a module's own path
export EVH_TAXONOMY="${EVH_TAXONOMY:-$EVH_ROOT/config/visual_taxonomy.json}"
export EVH_API_BASE="${EVH_API_BASE:-https://api.openai.com/v1}"
export EVH_PYTHON="${EVH_PYTHON:-python3}"
export RUN_ROOT="${RUN_ROOT:-$EVH_ROOT/runs}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$RUN_ROOT/cache/matplotlib}"
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export TMPDIR="${TMPDIR:-/tmp}"
unset _EVH_CFG
