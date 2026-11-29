#!/usr/bin/env fish
# Step 3 seed queue: 3 formats x 3 seeds = 9 CE runs, every run under its own run id (never overwrites).
#   formats: frege, data_only, plain_inst_data      seeds: 42, 1337, 2026  (frege 42 is retrained too)
# - Preflight: refuses to start if another 22_train_ce.py is running; then the three audits (CLAUDE.md
#   section 8). Any audit failure stops the queue before training.
# - Each run gets run_id = local time YYYYmmdd-HHMMSS; artifacts are ce_<fmt>_seed<N>_<run_id>* (src/run_ids.py).
# - nvidia-smi power limit, clocks, P-state, temperature and throttle reasons are written at the top of each
#   run's log (and once more at the end of the run), plus the git commit.
# - A failed run does not stop the queue; failures are listed at the end and the exit code is non-zero.
# - Manifest: reports/queues/<queue_id>.tsv (format, seed, run_id, status, rc, start, end, log).
#   Analysis: python scripts/compare_formats.py --manifest reports/queues/<queue_id>.tsv
# - GPU telemetry during training: nvidia-smi every 15 s -> reports/<run>_gpu.csv (power, P-state, clocks,
#   temperature, utilisation, memory, throttle reasons); a one-line summary is appended to the run's log.
#
# Usage (from anywhere):
#   fish scripts/run_queue_seeds.fish                                  # default 9 runs
#   fish scripts/run_queue_seeds.fish --deterministic                  # same, deterministic GPU algorithms
#   fish scripts/run_queue_seeds.fish --runs "frege:42 frege:42" --deterministic   # any list of format:seed
#   fish scripts/run_queue_seeds.fish --runs "frege:42" --deterministic --save-all-epochs   # + weights after every epoch

argparse 'd/deterministic' 'r/runs=' 's/save-all-epochs' -- $argv; or exit 2

set -l root (realpath (dirname (status filename))/..)
cd $root; or exit 1
set -l py $root/.venv/bin/python

set -l runs
if set -q _flag_runs
    set runs (string split -n ' ' -- $_flag_runs)
else
    for fmt in frege data_only plain_inst_data
        for seed in 42 1337 2026
            set -a runs $fmt:$seed
        end
    end
end
for r in $runs
    if not string match -qr '^(frege|data_only|plain_inst_data):[0-9]+$' -- $r
        echo "invalid run '$r': expected <frege|data_only|plain_inst_data>:<seed>"
        exit 2
    end
end
set -l det_args
set -l det_label no
if set -q _flag_deterministic
    set det_args --deterministic
    set det_label yes
end
set -l save_args
set -l save_label no
if set -q _flag_save_all_epochs
    set save_args --save-all-epochs
    set save_label yes
end
set -l n_runs (count $runs)

function stamp
    date '+%Y-%m-%d %H:%M:%S'
end

function gpu_state
    # one header line + one value line; "N/A" fields are printed as nvidia-smi gives them
    nvidia-smi --query-gpu=timestamp,power.draw,enforced.power.limit,power.default_limit,power.max_limit,pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks_event_reasons.active --format=csv
    nvidia-smi -q -d PERFORMANCE | string match -r -- '^\s+\S.*: Active$'; or echo "  (no active clock event reasons)"
    echo "GPU compute processes:"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; or true
end

function gpu_summary --argument-names csv
    # min / mean / max of power and SM clock, and how many samples were in each P-state
    awk -F', ' 'NR > 1 && $2 ~ /W/ {
        p = $2 + 0; c = $5 + 0; n++; sp += p; sc += c
        if (n == 1 || p < pmin) pmin = p; if (p > pmax) pmax = p
        if (n == 1 || c < cmin) cmin = c; if (c > cmax) cmax = c
        ps[$4]++
    } END {
        if (n == 0) { print "  (no GPU samples)"; exit }
        printf "  samples %d | power W min/mean/max %.1f/%.1f/%.1f | SM MHz min/mean/max %d/%d/%d | P-states:", n, pmin, sp/n, pmax, cmin, sc/n, cmax
        for (k in ps) printf " %s=%d", k, ps[k]; printf "\n"
    }' $csv
end

if pgrep -f 'src/22_train_ce.py' >/dev/null
    echo "["(stamp)"] STOP: another 22_train_ce.py is already running:"
    pgrep -af 'src/22_train_ce.py'
    exit 1
end

echo "["(stamp)"] preflight: audits"
$py -m pytest tests -q -rs; or begin; echo "["(stamp)"] STOP: pytest failed"; exit 1; end
$py tests/mutation_check.py; or begin; echo "["(stamp)"] STOP: mutation_check failed"; exit 1; end
$py src/12_verify_agent_claims.py; or begin; echo "["(stamp)"] STOP: 12_verify_agent_claims failed"; exit 1; end

set -l queue_id (date '+%Y%m%d-%H%M%S')
mkdir -p reports/queues
set -l manifest reports/queues/$queue_id.tsv
printf 'format\tseed\trun_id\tstatus\trc\tstart\tend\tlog\tdeterministic\n' > $manifest
echo "["(stamp)"] queue $queue_id -> $manifest"

echo "["(stamp)"] runs: $runs | deterministic: $det_label | save all epochs: $save_label"

set -l failures
set -l n_ok 0
for r in $runs
        set -l fmt (string split ':' -- $r)[1]
        set -l seed (string split ':' -- $r)[2]
        # run ids are second-resolution timestamps; wait one second so two runs can never share one
        sleep 1
        set -l run_id (date '+%Y%m%d-%H%M%S')
        set -l name ce_{$fmt}_seed{$seed}_{$run_id}
        set -l log reports/$name.log
        if test -e $log; or test -e checkpoints/$name
            echo "["(stamp)"] SKIP $name: artifacts already exist (refusing to overwrite)"
            set -a failures "$name (artifacts existed)"
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $fmt $seed $run_id skipped -1 (stamp) (stamp) $log $det_label >> $manifest
            continue
        end

        set -l t0 (stamp)
        echo "["$t0"] START $name (format=$fmt seed=$seed run_id=$run_id) -> $log"
        begin
            echo "##### QUEUE $queue_id | run $name | start $t0"
            echo "##### git: "(git rev-parse --short HEAD)" | uncommitted files: "(git status --porcelain | count)
            echo "##### deterministic: $det_label"
            echo "##### save all epochs: $save_label"
            echo "##### GPU STATE AT START"
            gpu_state
            echo "#####"
        end > $log 2>&1

        set -l gpulog reports/{$name}_gpu.csv
        nvidia-smi --query-gpu=timestamp,power.draw,enforced.power.limit,pstate,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used,clocks_event_reasons.active --format=csv -l 15 > $gpulog 2>&1 &
        set -l gpu_pid $last_pid

        $py -u src/22_train_ce.py --format $fmt --seed $seed --run-id $run_id $det_args $save_args 2>&1 | tee -a $log
        set -l rc $pipestatus[1]

        kill $gpu_pid 2>/dev/null
        begin
            echo "##### GPU STATE AT END (rc=$rc)"
            gpu_state
            echo "##### GPU DURING RUN ($gpulog, every 15 s)"
            gpu_summary $gpulog
        end >> $log 2>&1

        set -l t1 (stamp)
        if test $rc -eq 0
            set n_ok (math $n_ok + 1)
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $fmt $seed $run_id ok $rc $t0 $t1 $log $det_label >> $manifest
            echo "["$t1"] DONE  $name"
        else
            set -a failures "$name (exit $rc, see $log)"
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $fmt $seed $run_id failed $rc $t0 $t1 $log $det_label >> $manifest
            echo "["$t1"] FAIL  $name exit $rc (see $log); continuing with the next run"
        end
end

echo "["(stamp)"] queue $queue_id finished: $n_ok/$n_runs ok, "(count $failures)" failed"
if test (count $failures) -gt 0
    echo "FAILED RUNS:"
    for f in $failures
        echo "  - $f"
    end
    echo "manifest: $manifest"
    exit 1
end
echo "manifest: $manifest"
