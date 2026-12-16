#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s {analyse|all|check} [new-output-directory]\n' "${0##*/}" >&2
    exit 2
}

(( $# >= 1 && $# <= 2 )) || usage
mode=$1
case "$mode" in
    analyse|all|check) ;;
    *) usage ;;
esac

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

if [[ "$mode" == check ]]; then
    (( $# == 1 )) || usage
    cd "$repo_root"
    exec "$python_bin" -m experiments.revision.check
fi

if [[ $# == 2 ]]; then
    mkdir -- "$2"
    output_dir=$(cd -- "$2" && pwd)
else
    output_dir=$(mktemp -d "${TMPDIR:-/tmp}/dca-revision.XXXXXXXX")
fi
printf 'Revision outputs: %s\n' "$output_dir"
cd "$repo_root"
records=results/revision
cp "$records"/legacy_{gaps,tuning_knapsack,tuning_feature}.csv "$output_dir/"

if [[ "$mode" == all ]]; then
    "$python_bin" -m experiments.revision.check > "$output_dir/validation_checks.json"
    for domain in knapsack feature; do
        "$python_bin" -m experiments.revision.benchmark "$domain" "$output_dir" --workers "${WORKERS:-4}"
    done
else
    for file in knapsack_runs.csv feature_runs.csv outer_splits.json; do
        gzip -dc -- "$records/$file.gz" > "$output_dir/$file"
    done
    cp "$records"/{instances,dataset_metadata,knapsack_environment,feature_environment,validation_checks}.json "$output_dir/"
    cp "$records"/{knapsack,feature}_tuning.csv "$output_dir/"
fi

"$python_bin" -m experiments.revision.analyse "$output_dir"
