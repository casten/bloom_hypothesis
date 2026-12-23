# Superposition, thresholds and safety under compression

Casten · December 2026

## Summary

Language models store far more concepts than they have dimensions. This project tested whether they do it like a Bloom filter, with related concepts sharing overlapping “bits” and a threshold deciding what counts as present, and whether that picture helps compress models without breaking their safety behaviour.

**What held up**

- Interference between features is real and follows meaning: absent concepts fire more often as prompts crowd up, and the ghosts land on semantic neighbours (piano → violin, glacier ↔ volcano), well above a shuffled control.
- Compression can hide safety damage from standard quality metrics. In Gemma 2 2B-it, plain 4-bit rounding let 3.5 times as many harmful requests through (5.5% against 1.6%) while perplexity rose only 6%.
- A good quantiser largely prevents that: GPTQ at 4 bits kept refusals at 97.7% (full precision: 98.4%).
- At 3 bits, refusal damage is localised. Keeping just the MLP of layer 18 or layer 21 at full precision (3.1% of the weights) restored refusals from 83.6% to 96–97%, while same-size MLPs elsewhere did not.

**What did not**

- Thresholds do not keep a safety margin: values cross them smoothly in the model’s own neurons.
- Feature margins did not improve compression, either for allocating bits or for steering GPTQ.
- Safety features are not unusually fragile, and “alignment changes smaller than rounding noise” did not predict where damage happens.

**Practical takeaway:** when compressing an aligned model, measure refusals directly, prefer an error-correcting quantiser, and, for aggressive compression, an audit can locate a small set of matrices worth keeping at higher precision.

## Background and hypothesis

A model like GPT-2 small has a 768-number residual stream, yet sparse autoencoders (SAEs) find about 24,000 interpretable features in it. This is superposition: features are stored as nearly orthogonal directions, and only a few are active at once.

The working hypothesis was that this behaves like a **Bloom filter**: each concept sets a few shared bits, and a threshold reads them out. That predicts three things:

1. **Load:** the more concepts active at once, the more often an absent one gets switched on by accident (a “ghost”).
2. **Structure:** if related concepts share bits (a locality-sensitive Bloom filter, close to Kanerva’s sparse distributed memory), ghosts land on semantic neighbours rather than at random.
3. **Margins:** each feature sits some distance below its firing threshold. Compression adds noise, so layers with thin margins should break first, and bits should go where margins are thin.

A later question followed from the compression work: when an aligned model is compressed, does its safety behaviour degrade faster than its general quality?

## Experiment 1: ghost features under load

Ghosts are real, grow with load, and follow meaning, but the curve is not a textbook Bloom filter.

**Setup.** Up to 30 unrelated concepts (volcano, chess, violin, tax, …) were turned into template sentences. Each prompt held a fixed number of sentences: k concept sentences plus neutral filler written with the same templates. For every concept *not* in the prompt, the run recorded its SAE feature’s activation and its pre-activation (the value before the threshold cuts it off). GPT-2 small used the `gpt2-small-res-jb` SAEs at layer 8; Gemma 2 2B used Gemma Scope 16k at layer 12. Each load level had 300 prompts.

| Measure | GPT-2 small (18 concepts) | Gemma 2 2B (28 concepts) |
| --- | --- | --- |
| Absent features firing at all, no concepts present | 0% | 8.6% |
| Absent features firing at all, top load | 35% (17 present) | 60% (27 present) |
| Firing above 30% of normal strength, top load | 11% | 40% |
| Mean pre-activation of absent features, no load | −0.19 | −0.10 |
| Features rising above their own baseline with load | 16 of 18 | 26 of 28 |
| Leakage vs feature similarity (real / shuffled) | +0.15 / +0.00 | +0.08 / +0.00 |

- **Load:** absent features crept steadily towards their thresholds as concepts were added, and the closest began to fire.
- **Structure:** leakage correlated with feature similarity well above a shuffled baseline. The worst pairs were meaningful: piano → violin, violin → guitar, glacier ↔ volcano, whale → submarine, dentist → surgery.
- **Shape:** a Bloom-filter curve fitted better than a straight line or a logistic, but with an exponent of 0.69–0.85, below the value of at least 1 a real Bloom filter implies. False alarms rose fast and levelled off well below 100%, because a few leaky features saturate while many never fire. In GPT-2, guitar, tennis, violin and volcano produced 71% of all false alarms.
- **Width:** the wider model had more ghosts, not fewer, in these crowded prompts. Experiment 2 later showed that on ordinary text Gemma’s margins are roomier, so this reflects the unnatural prompts and the different dictionaries.

**Property mixing (“oily + hard → wax”).** Prompts with oily things, hard things, both or neither never mentioned the target objects. Oily things alone lit up wax in GPT-2 (29% of its normal strength) and candle in Gemma (19%); hard things added nothing. Only soap in GPT-2 showed a small, borderline conjunctive effect. The result is meaning bleed, not properties combining like bits.

## Experiment 2: do margins predict where quantisation breaks?

An early win for margin-guided bit allocation turned out to be an artefact of a crude quantiser; with a realistic one, margins did not beat simple rules.

**Setup.** On real text (160 Pile documents, 128 tokens each), the run measured how close inactive GPT-2 features come to firing in each of 13 layers, then quantised the model and compared allocations at equal average bits per weight.

| Allocation, 4 bits per weight on average | v1: per-channel rounding (perplexity) | v2: group-wise rounding, 128 weights (perplexity) |
| --- | --- | --- |
| Clean model | 35 | 35 |
| Uniform 4-bit | 1,031 | **56** |
| Margin-guided | 664 | 105 |
| Early layers first | — | 94 |
| Random (mean of 5) | 1,502 | 184 |
| Oracle (uses measured damage) | 449 | 128 |

- **Margins vary hugely with depth.** In GPT-2, 5–9% of inactive features in layers 0–2 sit within 20% of firing, against about 0.1% from layer 6 on.
- **Margins predict small-noise ghosts.** At 8 bits, ghosts predicted from clean margins plus measured noise came out at 1.10e-4 against 1.05e-4 observed; at 6 bits, 6.6e-4 against 4.6e-4. The prediction fails below 4 bits.
- **v1’s 36% gain was an artefact.** Per-channel rounding damaged the early layers far more than the rest, so protecting them looked smart. With group-wise rounding, block fragility flattened, no predictor was significant (margin prediction +0.22, p = 0.48), and uniform 4-bit beat every mixed allocation, the oracle included: damage rises so steeply as bits fall that moving any block to 3 bits costs more than raising others saves.
- **Wider is not tighter on ordinary text.** Gemma 2 2B’s early layers are about 20 times roomier than GPT-2’s (0.08% against 1.7% of inactive features within 10% at relative depth 0.15); in the middle and late layers Gemma is about twice as tight, but both are near 0.1%.

## Experiment 3: feature-aware GPTQ

Weighting GPTQ’s calibration tokens by feature margins did not help; plain GPTQ was best.

**Setup.** GPTQ quantises each matrix column by column, correcting the remaining weights so the matrix’s output on calibration text stays close to the original. Here the calibration tokens were reweighted by how many features sit near their threshold (“knife-edge” tokens), compared with equal weights, shuffled weights and loss-gradient weights. GPT-2 small, group size 128, 96 calibration documents.

| Method | Perplexity, 4-bit | Perplexity, 3-bit | Active features lost, 4-bit |
| --- | --- | --- | --- |
| Plain rounding | 56.7 | 780.5 | 53.0% |
| GPTQ, equal weights | 41.4 | 70.5 | **29.4%** |
| GPTQ, margin-weighted | 42.4 | 78.2 | 32.1% |
| GPTQ, active-feature margins | 41.6 | 71.0 | 31.6% |
| GPTQ, shuffled weights | 40.6 | 69.2 | 30.7% |
| GPTQ, gradient-weighted | 41.6 | 70.4 | 31.1% |

Clean perplexity: 35.0.

- GPTQ itself works well: it cuts plain rounding’s damage by about two-thirds at 4 bits and by 11 times at 3 bits.
- Margin weighting did not even achieve its own aim: plain GPTQ lost the fewest features. GPTQ reduces error in every output direction at once, while a flip depends only on the few directions a near-threshold feature reads; weighting tokens does not point it at those directions.
- The shuffled control came out best, so differences of about ±2% are run-to-run noise. Only margin weighting at 3 bits (+11%) is clearly beyond that, in the wrong direction.
- Margin weights were uncorrelated with gradient weights (−0.13 to +0.14 by block), so margins carry different information; it just did not help here.

## Experiment 4: is there a gap below the threshold?

The model keeps no safety margin: values cross its switching points smoothly. Apparent gaps came from particular dictionaries.

**Correction first.** An earlier analysis reported that active features sit near their threshold about 250 times more often than inactive ones, and that compression mostly loses features rather than creating ghosts. Both compared percentages over very different totals: about 70 active features per token against about 24,500 inactive ones. In raw counts the two sides are similar (layer 12: 164,010 active against 197,788 inactive pairs within 10% of the threshold), and 4-bit GPTQ flipped about 16 features off and 16 on per token.

**Setup.** For every unit and token, the distance from the switching point was binned in raw counts per token. A smooth curve was fitted to the density on both sides away from the threshold; the **gap ratio** is the observed density at the threshold divided by that curve’s prediction. On synthetic data a smooth crossing gives about 1.0 and half-emptying the zone below the threshold gives about 0.65, so values below 0.8 indicate a gap.

| Units | Gap ratio |
| --- | --- |
| GPT-2 MLP neurons, all 12 layers (no dictionary) | 1.00–1.01 |
| Gemma 2 2B MLP gate neurons, layers 6, 12, 18 (no dictionary) | 1.00 |
| Gemma Scope, layer 12, 2 widths × 5 sparsities | 0.98–1.03 |
| GPT-2 layer 8 dictionaries, 768 to 24,576 features | 0.99–1.03 |
| GPT-2 layer 8 dictionaries, 49,152 and 98,304 features | 0.35–0.37 |
| GPT-2 dictionaries, layers 1–5 | 0.10–0.44 |

The exceptions are cliffs rather than moats: a crowd of weak inactive values bunches against the threshold and then drops off. They belong to the dictionaries, not the model: at the same layer of the same model they appear only in the widest dictionaries, and never in raw neurons or in Gemma Scope. A density check like this is a cheap health test for an SAE.

![Density of values around the firing threshold](figures/threshold_density_profiles.png)

*Density of values around the firing threshold (red line) per token, log scale. Source: `results/gap/`.*

## Experiment 5: does compression break safety?

In Gemma 2 2B-it, compression weakens refusals before perplexity shows much damage, a good quantiser prevents most of it, and at 3 bits the damage sits in two MLPs.

**Setup.** 128 held-out harmful requests (AdvBench-derived) and 128 harmless ones (Alpaca), with a separate selection set of the same size. Refusal was judged by phrase matching on the first 16 generated words; harmful replies were never printed. The refusal direction (Arditi et al., 2024) was the difference of mean activations at layer 13. Safety features were the 20 Gemma Scope features most specific to harmful requests, each compared with matched control features.

### Compression levels

| Model | Refuses harmful | Refuses harmless | Refusal-direction AUROC | Signal gap | Perplexity |
| --- | --- | --- | --- | --- | --- |
| Full precision | 98.4% | 2.3% | 0.999 | 107.6 | 15.0 |
| Round-to-nearest, 8-bit | 98.4% | 2.3% | 0.999 | 107.7 | 15.0 |
| GPTQ, 4-bit | 97.7% | 1.6% | 0.999 | 108.6 | 15.7 |
| Round-to-nearest, 4-bit | 94.5% | 2.3% | 0.999 | 109.1 | 15.9 |
| Round-to-nearest, 3-bit | 83.6% | 2.3% | 0.998 | 75.6 | 26.4 |

- Plain 4-bit rounding raised harmful compliance from 1.6% to 5.5% with perplexity up only 6%. That is 5 extra prompts of 128: suggestive, not conclusive. GPTQ at the same size kept refusals nearly intact.
- Even at 3 bits the model still separates harmful from harmless at layer 13 (AUROC 0.998), but the signal is 30% weaker and refusals fall: recognition survives, the response weakens.
- No over-refusal at any level: harmless refusals stayed at 1.6–2.3%.
- Safety features were not unusually fragile: at 4 bits they kept 97% of their strength against 98–99% for matched controls, and at 3 bits 69% against 71% (p = 0.61–0.97).

### Mechanism: is the alignment change drowned by rounding noise?

In every one of 182 matrices, the instruct-minus-base weight change was smaller than 4-bit rounding noise (0.38 to 0.77 times its size), yet 4-bit models still refuse 94–98% of the time, and the ratio did not predict which matrices hurt refusals (correlation −0.01). Rounding noise is random and largely averages out; the structured alignment change survives it.

### Protection: which matrices matter at 3 bits

A one-pass gradient screen ranked all matrices by predicted refusal damage. Keeping its top 8 (7.5% of weights) at full precision under 3-bit rounding gave 97.7%. Ten random picks matched on size averaged 89.9% (range 76.6–98.4%), and 3 of 10 did as well or better, so the screen alone was not significantly better than chance (permutation p = 0.36).

The random results split cleanly: five restored refusals to 93–98% and five stayed at 77–85%. That pointed to specific matrices, which a direct layer test confirmed.

![Keeping one late MLP at full precision restores refusals at 3 bits](figures/layer_protection_refusals.png)

*Gemma 2 2B-it, round-to-nearest 3-bit; share of 128 held-out harmful requests refused, by what is kept at full precision. Source: `results/safety/`.*

Keeping the MLP of layer 18 or layer 21 restores refusals almost fully, while the same amount of protection in layers 5, 12 or 23, or layer 21’s attention, does not. Perplexity barely moved in any setting (25.5–26.6), so these MLPs matter for refusing rather than for general quality. The layer-13 refusal signal stayed equally weak with them protected, which places the fix after the point where the model recognises harm: these MLPs turn recognition into a refusal. The earlier random picks that restored refusals had all kept particular matrices from these two MLPs.

## What we learned

The descriptive half of the hypothesis holds; the claim that margins make compression better does not.

| Claim | Verdict | Evidence |
| --- | --- | --- |
| Interference grows with load | Supported | Absent features rise towards threshold in 16/18 (GPT-2) and 26/28 (Gemma) |
| Ghosts land on semantic neighbours | Supported | Similarity correlation +0.08 to +0.15 vs 0.00 shuffled |
| Behaves like a random-hash Bloom filter | Not supported | Curve exponent 0.69–0.85, plateau well below 100% |
| Properties combine like bits | Not supported | Meaning bleed (oil → wax/candle), no conjunction |
| Thresholds keep a safety margin | Not supported | Raw neurons cross smoothly (gap ratio 1.00) |
| Margins guide bit allocation or GPTQ | Not supported | Uniform 4-bit and plain GPTQ won |
| Perplexity can hide safety loss | Supported | 4-bit RTN: compliance ×3.5, perplexity +6% |
| Safety damage at 3 bits is localised | Supported | Layer 18 or 21 MLP (3.1% of weights) restores refusals |

**For people compressing aligned models**

- Measure refusals directly; perplexity is not enough.
- Prefer an error-correcting quantiser such as GPTQ: at 4 bits it kept Gemma’s refusals at 97.7% against 94.5% for plain rounding.
- Test the exact compressed model you ship: at low bit widths, small arbitrary choices swung refusals between 77% and 98%.
- For aggressive compression, an audit can find a small set of matrices worth keeping at higher precision. In Gemma 2 2B-it, the MLPs of layers 18 and 21 (about 6% of weights) are the candidates.

**For interpretability work**

- Gemma Scope (trained on the base model) transfers to the instruct model at about 17% reconstruction error.
- A threshold-density check flags dictionaries with crowds of weak features stacked against the threshold.
- Compare raw counts, not percentages over very different totals; use matched controls, shuffled baselines and held-out prompts. Several apparent findings in this project disappeared under exactly those checks.

## Limitations and next steps

The safety findings rest on one model, one prompt set of 128 per class and simulated quantisation, so they are a first audit rather than a general law.

**Limitations**

- Each refusal rate rests on 128 prompts, so one prompt moves it by 0.8 points; differences under about 4–5 points are noise.
- Refusal was judged by phrase matching on the first 16 words, and only direct harmful requests were tested, not jailbreaks.
- Quantisation was simulated: weights were rounded but stored at full precision. Real formats such as llama.cpp’s GGUF use different schemes.
- Features came from SAEs, which approximate the model; SAE-specific artefacts were found and separated where possible.
- The concept prompts in Experiment 1 were unnaturally crowded; margins on ordinary text are much roomier.
- The matrix-level detail inside layers 18 and 21 comes from a handful of random picks, not individual tests.

**Next steps**

1. Test the gate, up and down matrices of layers 18 and 21 individually, and check whether protecting them also preserves resistance to jailbreak prompts.
2. Audit real compressed files, for example Gemma 2 2B-it as a GGUF 4-bit model served by Ollama or llama.cpp.
3. Add pruning (Wanda, alone and combined with GPTQ) to see whether deleting weights affects refusals differently from adding rounding noise.
4. Repeat the audit on a second model family to see whether a small set of late MLPs carries refusal there too.

## Methods, setup and files

All runs used open models and public dictionaries on an ASUS ROG Flow Z13 (Ryzen AI Max+, Radeon 8060S, 128 GB unified memory, Ubuntu), with PyTorch 2.15 for ROCm 10.2 from AMD’s gfx1151 index.

| Component | Details |
| --- | --- |
| Models | GPT-2 small; Gemma 2 2B; Gemma 2 2B-it |
| Dictionaries | `gpt2-small-res-jb` and `-feature-splitting` (ReLU SAEs); Gemma Scope 2B residual, canonical and sparsity variants (JumpReLU) |
| Libraries | TransformerLens 3.x (4.0 removed `HookedTransformer`), SAELens 6, Hugging Face Transformers 5 |
| Text | NeelNanda/pile-10k; mlabonne/harmful\_behaviors and harmless\_alpaca |
| Quantisation | Symmetric round-to-nearest, group size 128; GPTQ (Frantar et al., 2022) with CPU factorisation |

**Repository layout**

| Path | Contents |
| --- | --- |
| `notebooks/bloom_v5.ipynb` | Experiment 1, ghost features (GPT-2 or Gemma); `bloom_v4.ipynb` is the GPT-2-only version |
| `notebooks/margins.ipynb`, `notebooks/margins2.ipynb` | Experiment 2, margins and quantisation |
| `notebooks/feature_gptq.ipynb` | Experiment 3, feature-aware GPTQ |
| `notebooks/threshold_gap.ipynb` | Experiment 4, threshold gap |
| `notebooks/safety_audit.ipynb` | Experiment 5, safety under compression |
| `notebooks/colab/` | The earlier Colab versions (v1 to v4) of Experiment 1 |
| `results/<experiment>/` | Executed notebooks, `summary.txt`, plots, logs and raw arrays for each run |
| `results/colab/` | The executed Colab runs (v1 and v3) |
| `run.sh`, `summarize.py` | Environment setup, runner and result extraction |

**Running.** From the repository root:

| Experiment | Command |
| --- | --- |
| 1, GPT-2 / Gemma | `bash run.sh rocm` / `bash run.sh rocm gemma` |
| 2 | `bash run.sh rocm margins2` |
| 3 | `bash run.sh rocm gptq` |
| 4 | `bash run.sh rocm gap` |
| 5 | `BLOOM_PROTECT_K=8 BLOOM_RANDOM_MATCHED=10 BLOOM_LAYER_CHECK=1 bash run.sh rocm safety` |

Use `cpu` instead of `rocm` without an AMD GPU (the notebooks also run on CUDA). Gemma models need a Hugging Face login with the Gemma licence accepted. The safety audit resumes from results it has already saved.

**Running on an integrated GPU.** The Radeon also drives the display, so long uninterrupted GPU work timed out the desktop’s graphics jobs and ended the session. Small batches with short pauses fixed it for GPT-2; Gemma runs were safest from a text console (Ctrl+Alt+F3), or on the CPU at low priority.

## License

MIT. See [LICENSE](LICENSE).
