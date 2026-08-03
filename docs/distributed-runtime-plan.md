# FORGE: distributed worker and inference runtime — plan

**Status:** advisory / proposal — no code changed by this document
**Last updated:** 2026-08-03
**Decision record:** [adr/0002-distributed-runtime-boundary.md](adr/0002-distributed-runtime-boundary.md)
**Companion docs:** [roadmap.md](roadmap.md), [ecosystem-integrations.md](ecosystem-integrations.md), [future-work-guide.md](future-work-guide.md), [experiment-protocol.md](experiment-protocol.md)

## 1. What was asked, and the honest verdict

The request: a Rust/Candle distributed AI worker that pulls tasks from a central orchestrator, runs
a small model on household CPUs, returns results for credit; then GPU backends for NVIDIA, AMD, and
Apple Metal; then WebAssembly distribution; then specialist distillation from local devices — "the
ultimate AI development platform."

Three separate judgements, kept separate on purpose:

| Claim | Verdict |
| --- | --- |
| Rust belongs in this ecosystem | **Yes.** `Oneiroi` and `VIDEOCASTLE` are already Rust 2024 / 1.95 workspaces. This is not a new language bet; it is the ecosystem's existing one. |
| A distributed inference runtime is worth building | **Yes, with a narrowed thesis** (§2). The generic "rent your idle CPU for tokens" framing is the weakest version of the idea and loses to datacenter inference on cost (§13). |
| It should live inside PRIME | **No.** It is a sibling workspace. PRIME's role is specific, load-bearing, and different from what the proposal assumed (§3). |

The supplied blueprint code does not compile and has several correctness bugs that matter beyond
syntax — §5 corrects them line by line rather than waving at them.

## 2. The thesis worth building

The default framing — pay strangers for tokens — has a structural problem that shows up immediately
in the proposal's own "Challenge 1":

> How do you prevent a user from altering the client to return gibberish? Give the same task to
> three random homes and verify the text output matches closely.

"Matches closely" cannot be made rigorous across a heterogeneous fleet. Three workers on a CPU, a
CUDA GPU, and a Metal GPU running the same weights on the same prompt will produce **different
token sequences**, because the backends have different reduction orders, different fused kernels,
different accumulation dtypes, and different flush-to-zero behavior. Greedy decoding does not save
you: one argmax tie broken differently at token 12 diverges the whole suffix. So a similarity
threshold has to be loose enough to tolerate legitimate backend divergence, which is exactly loose
enough for a cheating worker to hide in.

Everyone in this space hits that wall. The interesting question is what you have that they don't.

**You have PRIME.** PRIME produces a deterministic, hashable, compiler-grounded description of what
a kernel *actually compiled to* on a specific target, and `compare_captures` already refuses to
compare captures whose `compiler`, `target`, `kernel`, or `stage` differ. That refusal is normally
described as a safety property. In a worker network it is the product:

> A task is not "run this prompt." A task is "run this prompt under this **execution contract**:
> these weight hashes, this tokenizer hash, this sampler seed, this dtype policy, and this set of
> PRIME conformance-capture fingerprints." Two results are comparable **if and only if** their
> contracts are comparable. Within one device class the contract demands bit-identical output.
> Across device classes, the tolerance is *derived from the capture diff*, not guessed.

That converts verification from a fuzzy text-similarity problem into an equality check plus a
declared, evidence-backed tolerance. It is the one thing in this design that a well-funded
competitor cannot trivially copy, because it requires the compiler-provenance layer you have
already spent this repository building.

Two consequences follow, and they should shape the whole product:

- **Bit-exactness is a tier, not an accident.** Workers advertise a device class; the orchestrator
  schedules verifiable work to classes with a registered conformance capture and unverifiable work
  elsewhere. A browser tab and an RTX 4090 are not interchangeable and should never be paid as if
  they were.
- **The scarce asset is not FLOPs.** §14 argues the specialist-distillation half of your intent is
  the commercially strong half, and that it is the same architecture pointed at a different input.

## 3. Boundary: what lives where

```text
ECOSYSTEM/
  PRIME/     Python + C++.   Evidence engine. Captures, diffs, bundles, conformance registry.
  FORGE/     Rust workspace. Runtime. Worker, orchestrator, engines, verification, distillation.
```

```mermaid
flowchart LR
  subgraph PRIME
    CAP[Capture schema 1.1.0]
    CONF[Conformance captures<br/>per device class]
    BUN[Regression / eval bundles]
  end
  subgraph FORGE
    ORCH[forge-orchestrator]
    WRK[forge-worker]
    ENG[forge-engine backends]
    VER[forge-verify policies]
  end
  CONF -->|execution contract| ORCH
  ORCH -->|leased task| WRK
  WRK --> ENG
  WRK -->|signed result| ORCH
  ORCH --> VER
  VER -->|acceptance evidence| BUN
  ENG -.->|device capture on enrollment| CONF
```

Hard rules, inherited from [future-work-guide.md](future-work-guide.md#1-decision-checklist-before-writing-code):

1. FORGE imports PRIME's **JSON**, never its Python internals.
2. `prime-obs` core `dependencies` stays `[]`. No `forge` extra, no HTTP client, no ledger.
3. `make check` stays GPU-free, network-free, stdlib-only, regardless of how large FORGE gets.
4. Acceptance language stays evidence-bounded: `accepted`, `rejected`, `unverified` — never
   `correct`.

## 4. Backend reality check

The proposal says "optimize for AMD, NVIDIA and Apple Metal" with Candle. Candle's device support is
narrower than that:

| Target | Candle support | Realistic path |
| --- | --- | --- |
| CPU (x86-64, aarch64) | Native, with MKL/Accelerate features | `candle-core` CPU backend |
| NVIDIA CUDA | Native `Device::new_cuda` | `candle-core` `cuda` feature; cuDNN optional |
| Apple Metal | Native `Device::new_metal` | `candle-core` `metal` feature |
| **AMD ROCm/HIP** | **Not supported** | Burn + CubeCL/wgpu (Vulkan), or FFI to a ggml/Vulkan runtime |
| Browser WebGPU | Not a Candle backend | Burn wgpu, or a WebGPU runtime; not Candle-on-WASM-CPU |

This is the single largest factual correction to the plan as proposed. AMD coverage is not a Candle
feature flag; it is a second engine implementation. Design for it from day one by putting every
backend behind one trait (§6, `forge-engine`) and treating Candle as *the first* engine rather than
*the* engine. The cost of not doing this is discovering it at the point where the worker binary,
the scheduler, and the verification layer all assume Candle's `Tensor` type.

"Coroutines on devices" is also worth naming precisely: what you want is an async **device
scheduler** — per-device work queues, admission control by VRAM/RAM headroom, and backpressure —
not coroutines executing on the GPU. That is `forge-worker`'s job and it is straightforward Tokio.

## 5. Corrections to the supplied blueprint

The pasted code has eleven defects. The syntax ones are cheap; the semantic ones would have
produced a worker that silently returns garbage, which is precisely the failure mode the
verification layer is supposed to catch.

| # | Defect | Consequence | Fix |
| --- | --- | --- | --- |
| 1 | `candle_core::safetensors::VarBuilder::from_mmap` | Does not exist | `candle_nn::VarBuilder::from_mmaped_safetensors(&[path], dtype, &device)`, still `unsafe` |
| 2 | `Config::config_1_5b_instruction()` for a 0.5B model | Wrong size *and* not a real constructor | Deserialize `config.json` into `qwen2::Config` |
| 3 | `Model::new` | `Model` is the base trunk | `ModelForCausalLM::new` — you need the LM head |
| 4 | `decode(&[t], skip_special_tokens=true)` | Python kwarg syntax in Rust | positional `decode(&ids, true)` |
| 5 | **Only the prompt's last token is fed to the model** | The prompt is never read. Output is unconditioned on the request. | Prefill the full prompt at `seqlen_offset = 0`, then decode one token at a time with a rising offset |
| 6 | No `seqlen_offset` argument | KV cache positions are wrong ⇒ wrong RoPE ⇒ garbage | `forward(&input, offset)`; `&mut self` |
| 7 | No `clear_kv_cache()` between tasks | Task N+1 is conditioned on task N's leftover cache | Clear at the start of every generation |
| 8 | "4-bit quantized, <600MB" but loads `.safetensors` as `DType::F32` | F32 0.5B ≈ 2 GB, not 600 MB | Quantized path is `quantized_qwen2::ModelWeights` from **GGUF** (Q4_K_M ≈ 400 MB) |
| 9 | EOS hardcoded to `151643` | `<\|endoftext\|>`, but Instruct chat ends on `<\|im_end\|>` (`151645`) | Resolve both by token string; stop on either |
| 10 | Weights loaded **inside** `run_cpu_inference`, i.e. per task | Load time dominates; SSD churn; defeats the point | Load once at startup, share behind the engine handle |
| 11 | `worker_wallet` is a client-supplied field in the result payload | Anyone can claim any wallet. Payout identity is asserted, not authenticated. | Worker registers a keypair; results are **signed**; server binds credit to the registered identity and ignores any wallet field in the body |

Defect 11 deserves emphasis: it is a bigger hole than the gibberish problem the proposal worried
about. Redundant sampling defends against *bad answers*; nothing in the proposed protocol defends
against *stolen credit*.

### 5.1 Corrected inference core (reviewed sketch, not compiled)

No Rust toolchain was run against this — it is a corrected design sketch, and the exact rank of
`ModelForCausalLM::forward`'s return has differed across Candle releases, so the narrow below is
written defensively.

```rust
// crates/forge-engine/src/candle_qwen2.rs
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::models::qwen2::{Config, ModelForCausalLM};
use tokenizers::Tokenizer;

pub struct Qwen2Engine {
    model: ModelForCausalLM,
    tokenizer: Tokenizer,
    device: Device,
    stop: Vec<u32>,
}

impl Qwen2Engine {
    /// Loaded once per process. Reloading weights per task dominates wall time for a 0.5B model
    /// and rewrites the same pages to disk over and over.
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        let config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .context("config.json")?;
        let tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;

        // Candle's CPU bf16 kernels are slower than f32; on accelerators bf16 halves bandwidth.
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        let shards = [dir.join("model.safetensors")];
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&shards, dtype, &device)? };
        let model = ModelForCausalLM::new(&config, vb)?;

        // Instruct turns end on <|im_end|>; base completions end on <|endoftext|>. Accept both,
        // resolved by string so a tokenizer swap cannot silently change the stop condition.
        let stop = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|t| tokenizer.token_to_id(t))
            .collect::<Vec<_>>();
        anyhow::ensure!(!stop.is_empty(), "tokenizer exposes no usable stop token");

        Ok(Self { model, tokenizer, device, stop })
    }

    pub fn generate(&mut self, prompt: &str, max_new: usize, seed: u64) -> Result<String> {
        // The cache is conversation state. Carrying it into the next task conditions that task on
        // an unrelated prompt, which reads as a nondeterministic worker to the verifier.
        self.model.clear_kv_cache();

        let templated =
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let prompt_ids = self
            .tokenizer
            .encode(templated, true)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec();

        // Seeded ArgMax, not bare argmax: the seed is part of the execution contract, so the same
        // (weights, tokens, backend, seed) must reproduce byte-identically or verification has
        // nothing to stand on.
        let mut sampler = LogitsProcessor::from_sampling(seed, Sampling::ArgMax);

        // Prefill the entire prompt at offset 0, then decode one token at a time. Feeding only the
        // last prompt token — as the original sketch did — discards the request.
        let mut input = Tensor::new(prompt_ids.as_slice(), &self.device)?.unsqueeze(0)?;
        let mut offset = 0usize;
        let mut out: Vec<u32> = Vec::with_capacity(max_new);

        for _ in 0..max_new {
            let logits = self.model.forward(&input, offset)?;
            let logits = match logits.rank() {
                3 => logits.i((0, logits.dim(1)? - 1))?,
                2 => logits.i(0)?,
                r => anyhow::bail!("unexpected logits rank {r}"),
            };
            let next = sampler.sample(&logits.to_dtype(DType::F32)?)?;

            offset += input.dim(1)?;
            if self.stop.contains(&next) {
                break;
            }
            out.push(next);
            input = Tensor::new(&[next], &self.device)?.unsqueeze(0)?;
        }

        // Decode once at the end. Per-token decoding splits multi-byte UTF-8 and drops BPE
        // leading spaces, so the streamed concatenation differs from the real detokenization —
        // and a verifier comparing bytes would flag honest workers.
        self.tokenizer.decode(&out, true).map_err(anyhow::Error::msg)
    }
}
```

### 5.2 Corrected network loop shape

```rust
// Lease, don't poll-and-hope. Every task carries a deadline; the orchestrator can re-issue an
// expired lease without double-crediting, because credit is bound to the signed submission.
loop {
    match client.claim(&worker_identity, &capabilities).await {
        Claim::Task(lease) => {
            let deadline = lease.expires_at;
            let result = engine.generate(&lease.task.prompt, lease.task.max_new, lease.task.seed);
            match result {
                Ok(text) => {
                    // Sign (lease_id, contract_hash, output_hash) — never trust a wallet field in
                    // the body. The server already knows which identity holds the lease.
                    let envelope = worker_identity.sign(ResultEnvelope::new(&lease, &text));
                    client.submit(envelope).await?;
                }
                Err(e) => client.report_failure(&lease, &e).await?,
            }
            backoff.reset();
        }
        // Long-poll returned empty, or the server is down. Jittered exponential backoff — a fixed
        // 5s sleep across N workers produces a synchronized thundering herd after any outage.
        Claim::Empty | Claim::Unavailable => backoff.sleep_with_jitter().await,
    }
}
```

## 6. Workspace layout

`ECOSYSTEM/FORGE/`, matching Oneiroi's conventions (workspace `resolver = "3"`, edition 2024,
`rust-version = "1.95"`, shared `[workspace.dependencies]`, pins commented with the reason).

| Crate | Responsibility | Depends on |
| --- | --- | --- |
| `forge-proto` | Wire types only: `ExecutionContract`, `TaskDescriptor`, `Lease`, `ResultEnvelope`, `Capability`. serde, no I/O. **This is the schema boundary — treat it with PRIME's versioning discipline.** | serde |
| `forge-engine` | `trait InferenceEngine` + `DeviceClass`. Backends behind features: `candle-cpu`, `candle-cuda`, `candle-metal`, `burn-wgpu` (AMD/Vulkan), `gguf-ffi` (fallback). | candle / burn, optional |
| `forge-weights` | Content-addressed model store: manifest, hash verification on load, mmap, LRU eviction, sliding layer cache, write-budget accounting (§11) | — |
| `forge-worker` | Node binary: capability probe, enrollment, lease loop, device scheduler, signed submission, local telemetry | proto, engine, weights |
| `forge-orchestrator` | Axum service: queue, leases, capability-aware scheduling, verification dispatch, credit ledger | proto, verify |
| `forge-verify` | `trait VerificationPolicy` — `BitExact`, `RedundantQuorum`, `SpotAudit`, `Attested`, `Unverified` (§10) | proto |
| `forge-conformance` | Reads PRIME captures; maintains the device-class determinism registry; emits contracts | proto |
| `forge-distill` | Consented local trace capture, redaction, dataset packaging, eval gating (§14) | proto |
| `forge-wasm` | Browser worker, `cdylib` (§12) | proto, engine |
| `forge-cli` | Operator tooling | all |

`forge-proto` is the piece most likely to be gotten wrong by growing organically. Give it a
`PROTO_VERSION`, reject unknown majors, and forbid unknown fields in strict mode — the same policy
`serialization.py` already enforces. A worker fleet you cannot version is a fleet you cannot
upgrade.

## 7. The execution contract

The central new type. Everything else in the design hangs off it.

```jsonc
{
  "contract_version": "1.0.0",
  "model": {
    "weights_hash": "sha256:…",       // content hash of every shard, not a HF repo name
    "tokenizer_hash": "sha256:…",
    "quantization": "q4_k_m",         // part of identity: q4 and f16 are different models
    "chat_template_hash": "sha256:…"  // template drift silently changes every output
  },
  "sampling": { "mode": "argmax", "seed": 7, "max_new_tokens": 256 },
  "numerics": { "dtype": "f32", "accumulate": "f32", "flush_to_zero": false },
  "device_class": "cpu-x86_64-avx512",
  "conformance": {
    "prime_capture_ids": ["…"],       // registered conformance captures for this class
    "determinism_class": "bit_exact"  // bit_exact | tolerant | unverified
  }
}
```

`determinism_class` is what the scheduler routes on:

- `bit_exact` — two workers in this class **must** produce identical output bytes. Verification is
  an equality check. Cheating is detectable at essentially zero cost.
- `tolerant` — comparable only within a tolerance derived from the PRIME capture diff between the
  classes involved. Requires a registered cross-class diff; refuses otherwise, exactly as
  `compare_captures` refuses mismatched targets today.
- `unverified` — no registered conformance. Eligible only for non-payable or independently
  checkable work.

## 8. Phase plan

Exit-gated, in the style of [roadmap.md](roadmap.md). Dates are not commitments.

```text
R0  Single-node truth              no network, no PRIME dependency
R1  Trusted fleet                  orchestrator, leases, signed identity
R2  Determinism registry           PRIME conformance captures; verification becomes real
R3  Multi-backend                  CUDA, Metal, then AMD
R4  Weight orchestration           7B+ via sliding cache
R5  Untrusted tier                 open enrollment, quorum, economics, abuse controls
R6  Browser reach tier             WASM, non-payable
R7  Specialist distillation        the commercially strong half
```

### R0 — Single-node truth

Make one machine produce a correct, *reproducible* answer. No network at all.

- `forge-engine` trait + `candle-cpu` backend, using §5.1 rather than the original sketch.
- `forge-weights` with hash-verified GGUF and safetensors loading.
- `forge-cli run --contract c.json --prompt …`.

**Exit criteria**
- [ ] The same contract on the same binary and machine reproduces byte-identical output across 100 runs.
- [ ] Two *different* machines in the same declared device class reproduce byte-identical output. (If they do not, the class definition is wrong — that is the finding, and it is a valuable one.)
- [ ] Measured tokens/sec recorded for the CPU baseline, so later claims have a floor to compare against.
- [ ] Cold-start weight load measured separately from generation.

### R1 — Trusted fleet

Orchestrator plus workers on machines you control. No payouts, no strangers.

- Enrollment: worker generates a keypair, registers, receives an opaque worker id.
- Lease protocol with deadlines, re-issue on expiry, exactly-once credit keyed on lease id.
- Long-poll claim; jittered exponential backoff.
- Capability probe: device class, RAM/VRAM headroom, thermal/power hints, backend features.

**Exit criteria**
- [ ] 3 machines × 1000 tasks: zero lost, zero double-credited, zero unbounded retries.
- [ ] Killing a worker mid-task re-issues the lease and credits exactly one submission.
- [ ] A forged wallet field in the body changes nothing about who is credited.

### R2 — Determinism registry (first PRIME dependency)

- `forge-conformance` ingests PRIME captures per device class and stores them addressed by
  `(model, kernel set, device_class)`.
- `BitExact` and `SpotAudit` policies land.
- **Gated on** PRIME Phase 0 (fixtures, parity matrix) and Phase 2a (bundle manifest).

**Exit criteria**
- [ ] A worker patched to alter one token in one result is detected within a stated number of tasks, with a measured false-positive rate on honest workers.
- [ ] A cross-class comparison with no registered diff is **refused**, not approximated.
- [ ] Every acceptance decision is reconstructible offline from stored evidence without a GPU.

### R3 — Multi-backend

CUDA → Metal → AMD, in that order (difficulty, not popularity). AMD is a second engine
implementation, not a flag (§4).

**Exit criteria**
- [ ] A per-backend parity matrix in FORGE's docs, in the same shape as [future-work-guide.md](future-work-guide.md#parity-matrix-maintain-this-table-as-ops-grow)'s.
- [ ] Each backend has a registered conformance capture or is explicitly marked `unverified`.
- [ ] Divergence between backends on a fixed contract is *characterized* (which token, which op) rather than tolerated by widening a threshold.

### R4 — Weight orchestration

Answers the proposal's Challenge 2. See §11.

### R5 — Untrusted tier

Open enrollment. **Do not start before R2 works** — otherwise redundancy is the only defense and
redundancy multiplies cost by the replication factor (§13).

### R6 — Browser tier

See §12. Non-payable or independently verifiable only.

### R7 — Specialist distillation

See §14. This is where the plan stops being a compute market and starts being a product.

## 9. The three challenges, answered

**Challenge 1 — malicious workers.** Redundant sampling with fuzzy text matching is the weak
answer (§2). The strong answer is the execution contract: within a `bit_exact` class, verification
is byte equality, so a spot audit at rate *p* catches a cheater who defects on fraction *f* of
tasks with probability `1 - (1-pf)^n` over *n* tasks — a number you can actually set a policy
against, unlike a similarity threshold. Reserve quorum redundancy for `tolerant` classes where
equality genuinely does not hold.

**Challenge 2 — dynamic weight orchestration.** §11.

**Challenge 3 — WASM.** §12, with the reach-versus-throughput distinction made explicit.

**Challenge 4 (not in the proposal) — credit authentication.** Defect 11 in §5. Payout identity
must be cryptographic and server-side, never a field in the result body.

**Challenge 5 (not in the proposal) — what the network is allowed to run.** A "send arbitrary
prompts to volunteers' machines" endpoint is an abuse magnet: it launders attribution for whatever
is generated, and it puts unreviewed content on strangers' hardware. Before open enrollment: task
class allowlisting, orchestrator-side content policy, per-submitter rate limits, and worker-visible
disclosure of what class of work a node has accepted. This is an R5 gate, not a nice-to-have.

## 10. Verification policy ladder

Implement as a trait so policy is per-task-class, not global.

| Policy | Mechanism | Cost | Use when |
| --- | --- | --- | --- |
| `BitExact` | Re-execute on any worker in the same class; compare bytes | 1× on audit only | Registered conformance, `bit_exact` |
| `SpotAudit` | Re-execute a sampled fraction on a trusted node | *p* × | Default for enrolled workers with reputation |
| `RedundantQuorum` | *k* independent workers, agreement threshold | *k* × | `tolerant` classes; new workers with no history |
| `Attested` | Platform attestation of the binary | ~0, but weak in practice | Supplementary signal only — never the sole gate |
| `Unverified` | None | 0 | Non-payable work; browser tier; user's own hardware |

Two rules that will be tempting to break and should not be:

- Reputation may adjust *audit rate*, never *acceptance*. A long-trusted worker that starts
  defecting must still be caught by the same mechanism, just less often sampled.
- Never let a widened tolerance stand in for a missing conformance capture. If the capture is not
  registered, the class is `unverified`. That is the whole discipline.

## 11. Weight orchestration (Challenge 2)

The proposal's "sliding cache of model layers... without burning consumer SSD lifespans" is the
right instinct with the wrong mechanism. Reading does not wear SSDs; **writing** does. The wear
risk is not layer paging — it is re-downloading weights, decompressing to a temp file, and
rewriting the same bytes every session.

Design:

- **Content-addressed store.** `~/.forge/weights/<sha256>/`. Downloaded once, verified on write,
  never rewritten. Weight identity is the hash, so cache invalidation does not exist.
- **mmap + let the OS page.** For a 7B Q4 model (~4 GB) on a 16 GB machine, `mmap` plus the page
  cache outperforms a hand-rolled layer cache and writes nothing. Hand-rolled paging is only worth
  it when the model genuinely exceeds RAM.
- **Layer streaming only past that point.** Sequential transformer layers are a near-perfect
  streaming access pattern: prefetch layer *n+1* while computing *n*. Bound resident layers by a
  configured RAM budget; evict by position, not LRU (LRU is wrong for a strictly sequential walk).
- **Write budget accounting.** Track bytes written per day and expose it. A worker should be able
  to say "this node has written 1.2 GB this week" — that is the honest answer to the SSD concern,
  and it is measurable rather than reassuring.
- **Refuse rather than thrash.** If a contract needs a model that does not fit the declared budget,
  the worker declines the capability instead of swapping itself to death. Declining is cheap;
  a thermally throttled, swap-thrashing node poisons its own latency statistics and the
  scheduler's model of the fleet.

**Exit criteria (R4)**
- [ ] 7B Q4 runs on a 16 GB machine at a recorded tokens/sec.
- [ ] Steady-state disk **writes** during sustained inference are ~0 after first download.
- [ ] Exceeding the RAM budget produces a declined capability, not a swap storm.

## 12. WebAssembly tier (Challenge 3)

Compiling to WASM is real — Candle has working browser examples — but the proposal's framing
("open a tab, lease your browser's CPU cores for profit") overstates what the tier can be.

Constraints that are not negotiable:

- **wasm32 has a 4 GB address ceiling**, and browsers cap allocations well below it. Small
  quantized models only.
- **Threads require `SharedArrayBuffer`**, which requires COOP/COEP headers and
  `wasm-bindgen-rayon`. Without it you get one core, not "your cores."
- **SIMD requires `+simd128`** and a build targeting it explicitly.
- **The model downloads per session** unless cached in OPFS or the Cache API — hundreds of MB.
- **WebGPU, not WASM CPU, is the real browser compute path** — which means a different engine than
  `candle-cpu` (§4), i.e. `burn-wgpu`.
- **A browser tab is fully attacker-controlled.** The JS context can be instrumented, the WASM
  memory rewritten, results forged. Attestation does not exist here in any meaningful form.

So the honest position: **the browser tier is a distribution and onboarding channel, not a
throughput tier.** It is excellent for "try the network in ten seconds," for demos, and for
donated-cycle framing. It should be `determinism_class: unverified` and either non-payable or
restricted to tasks whose results are independently checkable (a search whose answer verifies in
one step, a proof check, a hash preimage — not free-form generation). Paying a browser tab for
unverifiable tokens is paying an attacker.

## 13. Economics, stated plainly

This is not a moral objection; it is a sizing input, and getting it wrong late is expensive.

- Residential CPU inference of a 0.5B model runs at single-digit to low-tens tokens/sec. Datacenter
  GPU inference of the same model runs at orders of magnitude more per dollar of capital and per
  joule, with batching that a single-request home node cannot exploit at all.
- **Verification multiplies cost.** 3× redundancy triples it. Spot audit at rate *p* multiplies by
  `1 + p`. This is the strongest argument for the `bit_exact` tier: it lets you run *p* low.
- Residential electricity is typically 2–4× industrial rates, before the worker's hardware
  amortization.
- Therefore: **generic token generation on volunteer CPUs does not beat an API on price.** Any
  business case resting on "cheaper tokens" is resting on nothing.

The defensible niches, in order of strength:

1. **Data that cannot leave the device.** Privacy-constrained workloads where the alternative is
   not a cheaper API but *no API at all*. Price is set by the constraint, not by tokens/sec.
2. **Specialist output.** §14. The scarce input is the human expert and their private corpus, not
   the FLOPs.
3. **Latency-insensitive embarrassingly parallel batch work.** Overnight evaluation sweeps,
   synthetic data generation, large-scale scoring.
4. Generic on-demand token serving. Weakest. Do not lead with it.

Two adjacent realities to settle before R5, not after: paying anonymous participants raises KYC/AML,
tax-reporting, and (depending on token design) securities questions in most jurisdictions; and an
open compute network invites abuse. Recommendation: **launch R1–R4 as a trusted/consented fleet
with account-based credit, and treat crypto payouts as a later, separately-designed decision.**
Nothing in R0–R4 requires a token, and building one early constrains every design choice after it.

## 14. Specialist distillation — the strong half

Buried in the request is the best idea in it: *"specialist distillation trained by specialists from
their SLM local device."*

Reframed: a domain expert runs a small model locally, works with it on real problems using data
they cannot upload, and the *interaction* — corrections, preferences, accepted and rejected
outputs — is the training signal. The network's product is not their CPU time. It is a distilled
specialist model that could not have been trained centrally because the data never legally or
practically could have been centralized.

Why this fits the rest of the architecture rather than being a bolt-on:

- It is the **same worker binary** — local inference on consumer hardware.
- It needs the **same execution contract** — a distillation dataset is worthless if you cannot say
  which model, quantization, template, and numerics produced it. This is exactly what §7 defines.
- It needs the **same evidence discipline** — and PRIME already has the vocabulary. A specialist
  model's eval is a bundle: pinned contract, correctness gate, unprofiled timings, honest
  provenance. The [experiment-protocol.md](experiment-protocol.md) bar transfers directly.
- The verification problem is *easier*: the expert is a consenting, identified participant, not an
  anonymous adversary. Most of R5's machinery is unnecessary here.

Requirements before R7 ships anything:

1. **Consent is explicit, granular, and revocable**, with local review of exactly what leaves the
   device. Default to nothing leaving.
2. **Redaction runs before packaging**, and the packaged artifact is inspectable by the contributor.
3. **A distilled specialist is gated on an eval bundle** — no publishing a model whose claimed
   competence is unmeasured. Same rule as PRIME's "no recommendation without a validation status."
4. **Contributor attribution survives distillation.** Whatever the credit mechanism, the dataset
   lineage has to be reconstructible, or the incentive collapses the first time it is disputed.

## 15. What PRIME changes

Small, additive, and confined:

| Change | Kind | Notes |
| --- | --- | --- |
| `metric.collection_mode`, `metric.tool`, `metric.perturbed` | Schema 1.1.0 additive | Already planned in [roadmap.md](roadmap.md#2b-metric-provenance-schema-minor-if-additive) — FORGE just makes it urgent |
| `metadata.extractor_class` | Schema 1.1.0 additive | Already planned |
| `metadata.device_class`, `metadata.runtime_backend`, `metadata.determinism_class` | Schema 1.1.0 additive | New; needed by `forge-conformance` |
| Conformance-capture convention | Docs only | A usage pattern over existing fields; no new fact kind |
| Bundle manifest | Phase 2a, already on the roadmap | FORGE's eval bundles reuse it verbatim |

Explicitly **not** changing: `models.py` core semantics, fact kinds, `compare_captures` behavior,
the C++ observer, the empty core dependency list, or `make check`'s constraints.

Every one of these follows the additive-minor rule in
[future-work-guide.md](future-work-guide.md#2-working-on-the-capture-schema) and needs the same
lockstep update (models, serialization, docs, tests, C++, fixture) plus a reject-case test per new
field.

## 16. Anti-roadmap for FORGE

Do not schedule, in roughly the order they will be tempting:

- A token or payout mechanism before R2 verification works.
- A web dashboard before the CLI is complete.
- Training or fine-tuning **on** worker devices before inference-tier verification is trusted.
- A general model-serving API competing with hosted inference on price (§13).
- Multi-model dynamic loading before single-model steady-state is measured.
- Anything that makes `determinism_class` a widened threshold instead of a registered capture.
- Adding a fifth backend before the parity matrix for the first three is complete.
- Moving any of this into `src/prime_obs/`.

## 17. Open decisions that need a human answer

These change the work materially and should not be resolved by assumption:

1. **Trust model at launch** — consented/known fleet with account credit, or open anonymous
   enrollment with token payouts? This plan assumes the former through R4 and treats the latter as
   an R5 decision, because R5's cost and legal surface are dominated by it.
2. **The first workload** — generic text generation (weak, §13), privacy-constrained inference,
   batch evaluation, or specialist distillation (strongest, §14)? R0–R2 are identical either way;
   R3 onward is not.
3. **AMD urgency** — if AMD is a launch requirement rather than a later tier, the engine trait has
   to be designed against Burn/CubeCL from R0 rather than Candle, which changes R0's code.
4. **Name.** "FORGE" is a placeholder chosen to sit alongside PRIME, Oneiroi, and VideoCastle.

## 18. Immediate next steps

1. Accept or amend [ADR 0002](adr/0002-distributed-runtime-boundary.md). Everything else depends on
   the boundary holding.
2. Answer decision 1 and 2 in §17.
3. Scaffold `ECOSYSTEM/FORGE/` as a Rust 2024 workspace matching Oneiroi's conventions, with
   `forge-proto` and `forge-engine` only.
4. Build R0 against the corrected engine in §5.1 and measure the two reproducibility criteria. If
   two machines in one declared device class do **not** produce identical bytes, stop and fix the
   class definition before writing any network code — the entire verification thesis rests on it.
5. In parallel and independently, close PRIME Phase 0 (fixtures, parity matrix, compatibility
   matrix). R2 cannot start before it.
