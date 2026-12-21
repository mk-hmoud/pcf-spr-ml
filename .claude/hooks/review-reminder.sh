#!/usr/bin/env bash
# Stop hook: non-blocking reminder of which reviewer agent fits this turn's
# uncommitted changes. Prints one advisory via systemMessage JSON. No subagent
# spawn, no blocking. Mapping mirrors CLAUDE.md "Review agents".
root="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
[ -n "$root" ] && cd "$root" 2>/dev/null || exit 0

files="$( { git diff --name-only HEAD 2>/dev/null; \
            git ls-files --others --exclude-standard 2>/dev/null; } | sort -u )"
[ -z "$files" ] && exit 0

reviewers=""
add() { case ",$reviewers," in *",$1,"*) ;; *) reviewers="${reviewers:+$reviewers,}$1";; esac; }

while IFS= read -r f; do
  [ -z "$f" ] && continue
  case "$f" in analysis/surrogate/*) add ml-reviewer;; esac
  case "$f" in analysis/*cv*)        add ml-reviewer;; esac
  case "$f" in model/*|server/*|pipelines/*|analysis/scout_sweep.py|analysis/mode_tracker.py)
       add code-reviewer;; esac
  case "$f" in docs/*|thesis/*|model/tier1*.py|analysis/validation/*)
       add scientific-reviewer;; esac
done <<< "$files"

[ -z "$reviewers" ] && exit 0
pretty="${reviewers//,/, }"
printf '{"systemMessage":"Review reminder: %s relevant for this turn'"'"'s uncommitted changes (see .claude/agents/). Consider running before committing."}\n' "$pretty"
exit 0
