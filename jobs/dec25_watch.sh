#!/bin/bash
# Dec 25: watch this session's jobs; exit (and so wake the session) on a real problem or after ~55 min.
# Twin pairs (VISION/ALL): a CANCELLED or FAILED twin task is fine when its log says another twin owns the lock or
# when it never started (cancelled pending by the winner). Usage: dec25_watch.sh <jobid> ...
JOBS=$(echo "$@" | tr ' ' ',')
for i in $(seq 1 110); do
  prob=""
  while read -r id st; do
    [ -z "$id" ] && continue
    case "$st" in
      COMPLETED|RUNNING|PENDING|REQUEUED|RESIZING) continue ;;
      CANCELLED*)
        el=$(sacct -j "$id" -X -n -o Elapsed | head -1 | tr -d ' ')
        [ "$el" = "00:00:00" ] && continue ;;                      # a pending twin cancelled by the winner
      FAILED)
        log=$(ls ~/sodsam/*"${id%_*}"*"${id##*_}".log 2>/dev/null | head -1)
        [ -n "$log" ] && grep -q "owns .*, exiting" "$log" && continue ;;
    esac
    prob="$prob $id:$st"
  done < <(sacct -X -j "$JOBS" -n -o JobID%20,State%20)
  dn=$(squeue -u "$USER" -h -o "%i %R" | grep DependencyNever | tr '\n' ' ')
  [ -n "$dn" ] && prob="$prob depnever:$dn"
  if [ -n "$prob" ]; then echo "PROBLEM:$prob"; break; fi
  sleep 30
done
date -u
sacct -X -j "$JOBS" -n -o JobID%16,JobName%14,Partition%8,State%12,Elapsed,NodeList%12
