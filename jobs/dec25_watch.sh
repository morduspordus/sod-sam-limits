#!/bin/bash
# Dec 25: watch this session's jobs; exit (and so wake the session) on a real problem or after ~55 min.
# Twin pairs (VISION/ALL): a CANCELLED or FAILED twin task is fine when its log says another twin owns the lock or
# when it never started (cancelled pending by the winner). Usage: dec25_watch.sh <jobid> ...
JOBS=$(echo "$@" | tr ' ' ',')
sec() {   # [d-]hh:mm:ss or mm:ss -> seconds
  local t=$1 d=0; case $t in *-*) d=${t%%-*}; t=${t#*-};; esac
  IFS=: read -r a b c <<< "$t"; [ -z "$c" ] && { c=$b; b=$a; a=0; }
  echo $(( d*86400 + 10#$a*3600 + 10#$b*60 + 10#${c%%.*} ))
}
for i in $(seq 1 110); do
  prob=""
  while read -r id st el tres; do
    [ -z "$id" ] && continue
    case "$st" in
      RUNNING)   # Dec 25: a job past 25 min that used under 5% of its time in CPU is stalled (watgpu1008 I/O)
        # CPU jobs only: sstat AveCPU under-reports GPU jobs (fresh_dec s1 showed 51 s while s0 logged 6 h)
        case "$tres" in *gpu*) continue ;; esac
        e=$(sec "$el"); if [ "$e" -gt 1500 ]; then
          cpu=$(sstat -j "$id.batch" -n --format=AveCPU 2>/dev/null | tr -d ' ' | head -1)
          [ -n "$cpu" ] && [ $(( $(sec "$cpu") * 20 )) -lt "$e" ] && prob="$prob $id:STALLED(cpu=$cpu,elapsed=$el)"
        fi; continue ;;
      COMPLETED|PENDING|REQUEUED|RESIZING) continue ;;
      CANCELLED*)
        [ "$el" = "00:00:00" ] && continue ;;                      # a pending twin cancelled by the winner
      FAILED)
        log=$(ls ~/sodsam/*"${id%_*}"*"${id##*_}".log 2>/dev/null | head -1)
        [ -n "$log" ] && grep -q "owns .*, exiting" "$log" && continue ;;
    esac
    prob="$prob $id:$st"
  done < <(sacct -X -j "$JOBS" -n -o JobID%20,State%20,Elapsed,AllocTRES%100 2>/dev/null | sed "s/CANCELLED by [0-9]*/CANCELLED/")
  dn=$(squeue -u "$USER" -h -o "%i %R" | grep DependencyNever | tr '\n' ' ')
  [ -n "$dn" ] && prob="$prob depnever:$dn"
  if [ -n "$prob" ]; then echo "PROBLEM:$prob"; break; fi
  sleep 30
done
date -u
sacct -X -j "$JOBS" -n -o JobID%16,JobName%14,Partition%8,State%12,Elapsed,NodeList%12
