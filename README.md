# parameter-golf

A sweep-and-select harness for small language-model training competitions, built
for OpenAI's Parameter Golf `track_10min_16mb`. The track trains a model on
FineWeb under hard caps (10 minutes of training and 10 minutes of evaluation on
8x H100, a 16 MB artifact, scored in bits per byte across multiple seeds), and
the leaderboard moves several times a day. Winning is less about one clever
architecture than about searching a configuration space fast and deciding which
config actually won once the seed-to-seed noise is accounted for.

This repository is the search-and-decide layer. It does four things:

1. Runs a factorial sweep over tokenizer, architecture, optimizer, and schedule.
2. Selects between configs with a Welch t-test on bits per byte (BPB), breaking
   ties by wallclock headroom.
3. Watches long runs and kills the ones that hang or diverge before they burn
   the budget.
4. Talks to whatever GPUs you have through a pluggable backend, so a free
   university SLURM cluster and a rented cloud box are a one-line config swap.

The training script itself is not here. The track supplies a base `train_gpt.py`
and entrants modify it; this harness drives that script and decides which run to
submit. What you get is the part that is reusable across competitions and the
part that is easy to get subtly wrong.

## What the numbers actually mean

The track scores in bits per byte:

```
val_bpb = (cross_entropy_nats / ln(2)) * (token_count / byte_count)
```

For reference, the configurations this harness was built to chase: the legal
single-phase-TTT baseline it reproduces (a published smear-attention plus
attention-gate submission) reports **1.07139 BPB at 587s of the 600s train
cap**, and the legal frontier on the track sat near **1.056 BPB** by late May
2026. The merged rank-1 reference is **1.0810 BPB**. The track's record bar is a margin of at least
0.005 nats at p<0.01 over that merged rank-1, which works out to a BPB delta of
about **0.00194** (a winning mean around **1.07906** or lower). Those thresholds
are the defaults in `pgolf.select.Constraints`; change them for your track.

The `byte_count` term is where submissions quietly break. It comes from a
per-token byte-length lookup table, and an off-by-one there (counting one extra
byte per token) lowers the reported BPB and produces a number nobody else can
reproduce. The tokenizer module builds that table carefully and pins the
boundary cases in tests. See [`docs/lut-byte-accounting.md`](docs/lut-byte-accounting.md).

## Method

### Factorial sweep

A sweep is a list of candidates in [`configs/matrix.yaml`](configs/matrix.yaml).
Each candidate is the base training script plus a set of environment-variable
deltas that change its behavior without editing code, across four axes:

- **Tokenizer**: BPE vocabulary size (the default build is SentencePiece BPE at
  vocab 8192 over FineWeb).
- **Architecture**: layer count, model width, head count and head dim. The full
  configuration the base script runs is 11 layers at width 512 with 8 heads; a
  triage proxy at 8 layers, width 384, 6 heads exists for cheaper sub-8-GPU
  runs that preserve candidate ordering without a leaderboard-comparable BPB.
- **Optimizer**: Adam beta2, the per-head query-key gain.
- **Schedule**: learning-rate warmdown fraction and floor.

The runner exports the deltas, runs the script under `torchrun`, parses the
result, and writes one `seed_<N>.json` per run. It is resumable: a candidate
whose result file already exists is skipped, so a disconnect costs you one run,
not the sweep.

### Selection by Welch t-test

Single-seed results are noisy, so a lower mean is not enough to call a winner.
The selector filters out anything that busts a hard cap (wallclock, artifact
size, an unverified byte-length table), ranks the survivors by mean BPB, and
breaks ties by wallclock: two configs at the same BPB are not equal, and the one
with more headroom under the time cap is both the safer submission and the
better base for more compute.

For the final call it runs a one-sided Welch t-test (unequal variance,
Satterthwaite degrees of freedom) of the winner's seeds against a baseline
reproduction. The implementation is pure Python with no scipy dependency: the
t-distribution CDF comes from the regularized incomplete beta function via
Lentz's continued fraction. Its t-statistic and degrees of freedom match
`scipy.stats.ttest_ind(equal_var=False)` to the digits that matter. A winner is
called record-eligible only when its mean clears the record ceiling, the
improvement is significant at p<0.01, and both hard caps hold on every seed.

There is also a power calculation (`required_n_for_power`) so you can decide how
many confirmation seeds a candidate needs before you pay for them.

### Divergence watchdog

An unattended sweep wastes the most money two ways: a run that hangs (the GPU
sits idle while the instance keeps billing) and a run that diverges (loss goes
to NaN or climbs, so every further step is wasted). The watchdog polls the
instance over the backend and pauses it on any of four conditions:

- the training wrapper finished (a sentinel file appears),
- GPU utilization stayed near zero for several consecutive polls, but only after
  bootstrap finished so a slow data-prep stage is not mistaken for a hang,
- the training log shows divergence (a NaN or Inf loss, or a loss climbing well
  above its running minimum),
- a hard wallclock cap is exceeded, as a backstop.

It retries the pause before giving up, because a transient SSH hiccup should not
leave a billing instance running.

### Pluggable backend

The pipeline talks only to a `Backend` protocol: provision, run a command,
report GPU utilization, pause, terminate. Two backends ship:

- `ssh`: any SSH-reachable rig you already started, configured from `PGOLF_SSH_*`
  environment variables.
- `slurm`: a SLURM login node that schedules jobs, configured from
  `PGOLF_SLURM_*`, with a variable GPU count for cheap triage.

Adding a paid cloud provider is implementing the protocol in one module and
registering it. Both shipped backends read credentials from the environment and
never pass them on the command line, so they stay out of the process table.

## Quickstart

Requires Python 3.10 or newer.

```bash
pip install -e ".[dev]"

# Run the test suite (no GPU, no network, no scipy needed)
pytest -q

# Lint
ruff check src tests
```

Use the selector on a directory of results without running anything else:

```bash
# Each candidate is a directory of seed_*.json result files.
pgolf-select top --candidates-dir outputs/candidates -k 3
pgolf-select significance \
    --winner-dir outputs/candidates/C04_beta2_0p95 \
    --baseline-dir outputs/candidates/C00_baseline
```

Drive an actual sweep (this is where you bring your own training script and
GPUs):

```bash
# 1. Point a backend at your GPUs
export PGOLF_BACKEND=ssh
export PGOLF_SSH_STR='ssh -p 22 user@gpu.example.com -i ~/.ssh/rig_key'
export PGOLF_SSH_GPU_COUNT=8

# 2. Record the instance handle
python scripts/provision.py

# 3. Start the watchdog in a separate shell
python scripts/watch.py outputs/instance.json &

# 4. Run the single-seed factorial, then read the top candidates
python scripts/run_sweep.py --instance-file outputs/instance.json \
    --matrix configs/matrix.yaml --seed 42 -k 3
```

Build a BPE tokenizer and its byte-length tables (needs the `tokenizer` extra,
`pip install -e ".[tokenizer]"`):

```python
from pgolf.tokenizer import TokenizerSpec, train_bpe_tokenizer

train_bpe_tokenizer(
    corpus_path="fineweb_docs.txt",       # one document per line
    output_prefix="fineweb_8192_bpe",
    spec=TokenizerSpec(vocab_size=8192),
)
```

## Architecture

```
src/pgolf/
  backends/        Backend protocol + SSH and SLURM implementations
    base.py          Instance handle, SSH helpers (argv, never shell=True)
    ssh_backend.py   pre-provisioned SSH-reachable rig
    slurm_backend.py SLURM login node, variable GPU count
    registry.py      get_backend() dispatch on PGOLF_BACKEND
  sweep/
    runner.py        build the per-candidate command, run it, persist results
    watchdog.py      poll and pause on done / idle / divergence / timeout
  select/
    stats.py         Welch t-test + power calc, no scipy
    selector.py      filter, rank by (BPB, wallclock), record-eligibility verdict
  tokenizer/
    bpe.py           SentencePiece BPE training + byte-length LUT construction

scripts/           thin CLI wrappers: provision, watch, run_sweep
configs/           example sweep matrix
tests/             fast unit tests (the CI smoke test)
```

The dependency boundary is deliberate. Selection and sweep orchestration need
only PyYAML, so they run on a laptop with nothing compiled. SentencePiece is an
optional extra used only to train a tokenizer.

## Scope and honesty

This is the harness, not a submission. It was built and dry-run-verified during
the competition; the GPU sweep it drives was held pending a compute decision, so
the repository ships no measured leaderboard result of its own. The reference
BPB figures above are the published numbers of the submissions it was built to
reproduce and beat, and the record-math thresholds the selector encodes. Bring
your own training script and GPUs to produce results.

## License

MIT. See [LICENSE](LICENSE).
