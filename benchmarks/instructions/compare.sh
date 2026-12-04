#!/usr/bin/env bash
# Run from a directory with base/ and head/ checkouts.
set -euo pipefail

harness="$PWD/head/benchmarks/instructions"
scratch=$(mktemp -d)
export SOLVE_INPUTS="$scratch/inputs"
mkdir -p "$SOLVE_INPUTS" results
for file in head/benchmarks/data/{netlib/{SC50A,LOTFI},maros-meszaros/PRIMALC5}.mps.gz; do
    gzip -dc "$file" > "$SOLVE_INPUTS/$(basename "$file" .gz)"
done

for side in base head; do
    # Use one driver and fixture set, but each solver revision's own dependency lock.
    mkdir -p "$side/examples"
    cp "$harness/solve.rs" "$side/examples/instruction_solve.rs"
    cargo build --release --locked --features mps --manifest-path "$side/Cargo.toml" --example instruction_solve
    export SOLVE_BINARY="$PWD/$side/target/release/examples/instruction_solve"
    export SOLVE_RESULTS="$PWD/results/$side"
    mkdir -p "$SOLVE_RESULTS"
    GUNGRAUN_HOME="$scratch/profiles/$side" cargo bench --locked --manifest-path "$harness/Cargo.toml" \
        --bench instructions -- --output-format=json > "$SOLVE_RESULTS/summaries.jsonl"

    git -C "$side" rev-parse HEAD > "$SOLVE_RESULTS/sha"
done
