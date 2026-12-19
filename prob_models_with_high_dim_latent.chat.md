# Probabilistic models with high-dimensional latent spaces and tractable likelihoods

**Created:** 7/21/2026 10:01:48
**Updated:** 7/23/2026 12:37:15
**Exported:** 7/23/2026 14:20:58
**Link:** [https://claude.ai/chat/bc941e06-a274-4953-a965-3f0f201b844a](https://claude.ai/chat/bc941e06-a274-4953-a965-3f0f201b844a)

## User:

> 7/21/2026 10:01:50

In the machine learnign literature, we have normalizing flows as one of the few models that support exact likelihood computation.

However, one big limitation is that they require diffeomorphisms, which means the dimensionality cannot change between domain and codomain.

On the other hand, a prime concept in machine learning is that embedding problems non-linearly into a higher dimensional space maks them easier to solve.

This dichotomy raises one big question: how can we build probabilistic models that simultaneously leverage high dimensional latent spaces, yet still allow us to tractably compute log-likelihoods, or at the very least *useful* bounds for them?

Consider a setup where we have a high dimensional latent space ℝᴺ, equipped with a simple reference distribution p(z) and a low dimensional input space ℝⁿ. we can have a decoder ϕ: ℝᴺ  -> ℝⁿ, z -> y=ϕ(z) which is surjective, and predictive distribution q(y)

Which architectural options do we have to model probabilistic models this way?

* can we get useful upper bounds on the NLL -log q(y) ?
* are there model version that give useful upper bounds on marginal NLLs, i.e. when y is only partially observed?

## Assistant:

> 7/21/2026 10:03:23

> Synthesized surjective decoder architectures and likelihood bound strategies comprehensively.
>
> - Synthesized surjective decoder architectures and likelihood bound strategies comprehensively.
> - **Done**

This is a well-posed question, and there's a whole strand of literature that lives exactly in this gap. Let me first pin down why the naive thing fails, then go through the architectural families.

## Why the direct route is intractable

If ϕ: ℝᴺ → ℝⁿ is a smooth submersion, the pushforward density is given by the co-area formula:

$$q(y) = \int_{\phi^{-1}(y)} \frac{p(z)}{\sqrt{\det\left(D\phi(z)\, D\phi(z)^\top\right)}}\, d\sigma(z)$$

i.e. an integral of the reference density over the entire (N−n)-dimensional fiber, weighted by the pseudo-determinant of the Jacobian. Except in special cases (linear ϕ with Gaussian p, i.e. probabilistic PCA), this integral is hopeless. Worse, a deterministic surjective decoder makes the posterior p(z|y) a singular distribution supported on the fiber, so vanilla ELBO machinery with densities doesn't directly apply either. Everything that works does so by giving the fiber integral a variational treatment.

## The unifying trick: a stochastic right-inverse

Almost all tractable constructions introduce a learned stochastic inverse — an "encoder" q(z|y) whose support lies on (or near) the fiber ϕ⁻¹(y) — and then apply Jensen. The cleanest instance is the **augmented normalizing flow** family (ANF, Huang et al. 2020; VFlow, Chen et al. 2020; equivalently the "slice" surjection in **SurVAE Flows**, Nielsen et al. 2020):

Take a bijective flow f: ℝᴺ → ℝᴺ and define ϕ = π ∘ f⁻¹, where π projects onto the first n coordinates. So the surjection is literally "invert the flow, drop coordinates." To evaluate y, you augment it with an auxiliary variable u ∈ ℝᴺ⁻ⁿ drawn from a learned conditional q(u|y), map z = f(y, u), and get

$$-\log q(y) \;\le\; \mathbb{E}_{u \sim q(u|y)}\Big[ -\log p\big(f(y,u)\big) - \log\big|\det J_f(y,u)\big| + \log q(u|y) \Big]$$

This is an **upper bound on the NLL**, with gap exactly KL(q(u|y) ‖ p(u|y)) — the true conditional of the dropped coordinates. So the bound is "useful" precisely to the extent your augmentation distribution matches the fiber posterior, which is a learnable quantity, and the whole thing is trained end-to-end by minimizing the bound. Multi-sample importance weighting (IWAE-style) tightens it monotonically, and in the limit recovers the exact NLL. Empirically ANF/VFlow showed that going to higher-dimensional latent spaces *improves* bits-per-dim over dimension-preserving flows of comparable size — direct evidence for your "embed higher to make it easier" intuition.

The other families are variations on this theme:

**VAEs and hierarchical VAEs.** Make the decoder stochastic, q(y|z), which regularizes the singular-posterior problem, and use the standard ELBO: −log q(y) ≤ E_{q(z|y)}[−log q(y|z)] + KL(q(z|y)‖p(z)). Hierarchical variants (Ladder VAE, NVAE, very deep VAEs) routinely use latent dimensionality far exceeding the data dimensionality and get competitive likelihood bounds. Gap is again a posterior KL.

**Diffusion models.** These are secretly the most extreme version of your setup: the latent is an entire trajectory (effectively infinite-dimensional; discretized, N = T·n), and the model is trained by an ELBO on −log q(y). Variational Diffusion Models (Kingma et al. 2021) made the bound tight enough to be SOTA in bits-per-dim. Two remarks worth making: (a) augmented diffusions like critically-damped Langevin diffusion (Dockhorn et al.) explicitly enlarge the state space with velocity variables — a literal ℝ²ⁿ latent — and still admit an ELBO; (b) the probability-flow ODE gives you *exact* likelihoods via the instantaneous change-of-variables formula, at the cost of an ODE solve, so diffusion models actually let you have both the bound (cheap) and the exact value (expensive).

**Continuously indexed flows** (Cornish et al. 2020) index a family of bijections by a continuous auxiliary variable and marginalize it variationally — same ELBO structure, motivated by the topological limitations of bijections.

**Exactly tractable special cases.** Linear-Gaussian surjections (PPCA, factor analysis) marginalize in closed form. Probabilistic circuits (sum-product networks, EiNets) can be read as latent-variable models with many discrete latents and give exact likelihoods by construction — worth keeping in mind as the "tractability gold standard," though they trade off expressivity per parameter.

One asymmetry to note: upper bounds on NLL (= lower bounds on log-likelihood) are the easy direction, since Jensen hands them to you. If you ever want the other side — certifying the NLL from below — you need annealed importance sampling / RAISE-style estimators, which are stochastic upper bounds on log q(y) only in expectation and much more expensive.

## Marginal NLL under partial observation

Say y = (y_O, y_M) and you want a bound on −log q(y_O). This is where architectures genuinely diverge:

**VAEs with conditionally factorized decoders** handle this almost for free. If q(y|z) = ∏ᵢ q(yᵢ|z), then q(y_O|z) = ∏_{i∈O} q(yᵢ|z) is available exactly, and

$$-\log q(y_O) \le \mathbb{E}_{q(z|y_O)}\big[-\log q(y_O|z)\big] + \mathrm{KL}\big(q(z|y_O)\,\|\,p(z)\big)$$

is a valid upper bound on the *marginal* NLL. The only architectural requirement is an encoder that accepts arbitrary observation masks — zero-imputation plus mask channels, or permutation-invariant set encoders as in the Partial VAE / EDDI line (Ma et al.). **MIWAE** (Mattei & Frellsen 2019) is exactly this with importance weighting, giving tightenable bounds on marginal likelihoods under MAR missingness. This is, in my view, the strongest practical answer to your second question: the high-dimensional latent acts as the bottleneck through which all coordinates are conditionally independent, and marginalization becomes coordinate deletion.

**Flows** are bad at this by default — a bijection couples all output coordinates, so ∫ q(y_O, y_M) dy_M has no structure to exploit. The fix is to build the arbitrary-conditioning capability into training: **ACFlow** (Li et al. 2020) trains flow models to represent q(y_M|y_O) and q(y_O) for arbitrary masks. Augmented flows can be adapted similarly by treating y_M as additional auxiliary dimensions to be variationally integrated out — i.e., missing coordinates just join u in the augmentation, and the same ELBO gives you an upper bound on −log q(y_O). That's a nice conceptual payoff of the ANF view: partial observation doesn't change the math, it only moves the cut between "observed" and "augmented" coordinates.

**Any-order autoregressive models** (order-agnostic NADE; XLNet-style training; ARDMs, Hoogeboom et al. 2021) train over random orderings, so you can place observed coordinates first in the ordering and read off arbitrary marginals. ARDMs give this as a bound (expectation over orderings), order-agnostic NADE similarly; a single fixed ordering gives exact marginals only for prefixes.

**Probabilistic circuits** again are the exact-marginal champions: any marginal or conditional is a single feed-forward pass. If tractable marginal queries are a hard requirement rather than a nice-to-have, this is the honest recommendation, possibly hybridized with neural components (e.g., as a decoder head).

**Diffusion models** are the weakest here. Inpainting-style conditioning (RePaint, reconstruction guidance) samples from an approximation of q(y_M|y_O) without a likelihood guarantee, and principled bounds on marginal likelihoods of subsets require extra variational machinery that mostly doesn't exist off-the-shelf yet.

One caveat spanning all of these: marginal-likelihood bounds under missingness are typically only meaningful for the observed-data likelihood under MAR assumptions; under MNAR you need to model the missingness mechanism jointly (not-MIWAE and successors).

## Summary picture

The dichotomy you describe dissolves once you accept a *variational* right-inverse of the surjection: augmented flows show that "bijection + projection" plus a learned fiber distribution gives NLL upper bounds whose gap is a KL you can drive down, and diffusion models show the same recipe scaled to its logical extreme. For partial observability, the decisive architectural property is not the latent dimension but **conditional factorization of the observation model given the latent** — VAE-style decoders and any-order ARMs have it, vanilla flows don't, and probabilistic circuits are built entirely around it.

## User:

> 7/21/2026 10:11:16

Let's consider being able to get upper bounds for marginal NLLs  a hard constraint. What concrete architecture would you recommend? Also please provide sources for the reference components.

## Assistant:

> 7/21/2026 10:12:21

> Synthesized hierarchical VAE architecture with flow priors and citations.
>
> - Synthesized hierarchical VAE architecture with flow priors and citations.
> - **Done**

## Recommendation in one sentence

Build a **missingness-aware importance-weighted VAE (MIWAE-style) with (i) an overcomplete latent z ∈ ℝᴺ, N > n, (ii) a flow-based prior on z, (iii) a strictly coordinate-wise factorized decoder, and (iv) a permutation-invariant, mask-aware encoder** — because this is the only family where the marginal-NLL upper bound is *architecturally guaranteed* for every observation pattern, rather than something you approximate after the fact.

The hard constraint does most of the work in narrowing the design space, so let me first make the load-bearing argument explicit, then give the concrete architecture.

## Why the constraint forces this design

You want, for any index set O ⊆ {1,…,n}, a computable B(y_O) with −log q(y_O) ≤ B(y_O). Write the generative model as z ∼ p(z), y ∼ q(y|z). Then

$$q(y_O) = \int p(z)\, q(y_O \mid z)\, dz$$

and Jensen with any encoder q(z|y_O) gives

$$-\log q(y_O) \;\le\; \mathbb{E}_{q(z|y_O)}\big[-\log q(y_O\mid z)\big] + \mathrm{KL}\big(q(z|y_O)\,\|\,p(z)\big).$$

This is a valid upper bound **iff q(y_O|z) itself is exactly computable**. That is the crux: marginalizing the decoder over y_M must be closed-form. The one architectural property that guarantees it for *all* masks simultaneously is conditional independence given the latent:

$$q(y\mid z) = \prod_{i=1}^{n} q(y_i \mid z) \quad\Rightarrow\quad q(y_O\mid z) = \prod_{i\in O} q(y_i\mid z).$$

So the decision tree is short: flows couple output coordinates through the bijection, so exact q(y_O|z) is unavailable (ACFlow works around this by *training* conditionals for masks, but then the marginal consistency between masks is approximate, not guaranteed — different masks can imply mutually inconsistent joints); any-order ARMs give bounds in expectation over orderings, which is workable but noisier and ties marginalization to sequence order; diffusion models don't currently offer principled subset-marginal bounds. The factorized-decoder latent variable model is the unique choice where the constraint holds by construction, and the "restrictive" factorization costs you nothing in principle because all coordinate dependencies can be routed through a sufficiently rich z — which is exactly your high-dimensional-latent premise. The expressivity burden then shifts to the prior and encoder, which is where the remaining architecture choices go.

## Concrete architecture

**Latent space and prior.** z ∈ ℝᴺ with N a few × n (for tabular/mid-dim data; for images think spatial latents). Don't use a plain 𝒩(0, I) prior — with a factorized decoder, prior expressivity is your main capacity lever. Use a normalizing-flow prior: p(z) = p₀(g⁻¹(z)) |det J_{g⁻¹}(z)|, with g a RealNVP/Glow-style coupling stack or rational-quadratic spline flow. This keeps log p(z) exact, so the bound remains a bound. (A hierarchical latent z = (z₁,…,z_L) à la Ladder-VAE/NVAE is the alternative capacity lever; the flow prior is simpler to get right at moderate scale, and the two compose if needed.)

**Decoder.** A single network z → parameters of n independent per-coordinate distributions. Match likelihood heads to data types: Gaussian or discretized-logistic mixtures for continuous coordinates, categorical for discrete, and for mixed tabular data follow the HI-VAE recipe of per-type heads. The factorization is non-negotiable; everything else about the decoder (depth, width, residual structure) is free.

**Encoder.** Must accept any mask. Two solid options, in order of preference for tabular/set-structured data: (a) a Partial-VAE/PointNet-style set encoder — represent each observed coordinate as (embedding of index i, value yᵢ), aggregate with a permutation-invariant pooling or a Set Transformer, output (μ, σ) of a Gaussian q(z|y_O); (b) for images/grids, zero-impute + concatenate the binary mask as extra channels into a CNN. Option (a) is cleaner because it makes mask-invariance structural rather than learned. If you want a tighter bound at fixed K, put a small conditional flow on the encoder posterior too — still tractable, still a bound.

**Objective.** Train with the missing-data IWAE bound (this is MIWAE):

$$\mathcal{L}_K(y_O) = -\,\mathbb{E}_{z_{1:K}\sim q(z|y_O)}\left[\log \frac{1}{K}\sum_{k=1}^{K} \frac{q(y_O\mid z_k)\,p(z_k)}{q(z_k\mid y_O)}\right] \;\ge\; -\log q(y_O),$$

which is monotonically non-increasing in K and converges to the true marginal NLL. Use K ≈ 5–50 during training with the doubly-reparameterized (DReG) gradient estimator to avoid the vanishing-encoder-signal pathology of large-K IWAE; at evaluation time crank K to 10³–10⁴ for reporting-quality bounds. Train with randomly sampled masks (vary |O| broadly, including the fully observed case) so the encoder amortizes over observation patterns; the fully-observed bound is then just the special case O = {1,…,n}, so you get your first question's answer for free from the same model.

**What this buys you downstream.** Conditional imputation q(y_M|y_O) via self-normalized importance sampling with the same K samples; per-coordinate predictive marginals in closed form given z; and mask-consistent bounds — B(y_O) for nested masks all come from one coherent joint model, which is the property ACFlow-style approaches can't certify.

## Caveats and the honest alternative

The bound is on the *observed-data* likelihood and is the right training/evaluation target under MAR missingness. If missingness is informative (MNAR), you must model the mask jointly — bolt on a missingness model s|y as in not-MIWAE; the architecture above extends directly since the mask model just adds factors to the importance weights. Second caveat: it is an upper bound on NLL with a KL gap you can shrink but not certify; if your application needs *exact* marginals (e.g., verified inference), the honest alternative remains probabilistic circuits (EiNets), accepting the expressivity-per-parameter tradeoff — or a hybrid where a circuit serves as the decoder's output layer.

## Sources for the components

Core objective and missing-data bounds: Kingma & Welling, "Auto-Encoding Variational Bayes," ICLR 2014 (arXiv:1312.6114); Rezende, Mohamed & Wierstra, ICML 2014 (arXiv:1401.4082); Burda, Grosse & Salakhutdinov, "Importance Weighted Autoencoders," ICLR 2016 (arXiv:1509.00519); Mattei & Frellsen, "MIWAE: Deep Generative Modelling and Imputation of Incomplete Data Sets," ICML 2019 (arXiv:1812.02633); Ipsen, Mattei & Frellsen, "not-MIWAE: Deep Generative Modelling with Missing Not at Random Data," ICLR 2021 (arXiv:2006.12871).

Mask-aware encoders: Ma et al., "EDDI: Efficient Dynamic Discovery of High-Value Information with Partial VAE," ICML 2019 (arXiv:1809.11142); Zaheer et al., "Deep Sets," NeurIPS 2017 (arXiv:1703.06114); Lee et al., "Set Transformer," ICML 2019 (arXiv:1810.00825).

Flow priors and posterior flows: Rezende & Mohamed, "Variational Inference with Normalizing Flows," ICML 2015 (arXiv:1505.05770); Dinh, Sohl-Dickstein & Bengio, "Density Estimation using Real NVP," ICLR 2017 (arXiv:1605.08803); Kingma & Dhariwal, "Glow," NeurIPS 2018 (arXiv:1807.03039); Durkan et al., "Neural Spline Flows," NeurIPS 2019 (arXiv:1906.04032); Tomczak & Welling, "VAE with a VampPrior," AISTATS 2018 (arXiv:1705.07120) as a cheaper prior alternative.

Hierarchical-latent alternative: Sønderby et al., "Ladder Variational Autoencoders," NeurIPS 2016 (arXiv:1602.02282); Vahdat & Kautz, "NVAE," NeurIPS 2020 (arXiv:2007.03898); Child, "Very Deep VAEs," ICLR 2021 (arXiv:2011.10650).

Mixed-type likelihoods: Nazabal, Olmos, Ghahramani & Valera, "Handling Incomplete Heterogeneous Data using VAEs" (HI-VAE), Pattern Recognition 2020 (arXiv:1807.03653).

Optimization of tight bounds: Rainforth et al., "Tighter Variational Bounds Are Not Necessarily Better," ICML 2018 (arXiv:1802.04537); Tucker et al., "Doubly Reparameterized Gradient Estimators," ICLR 2019 (arXiv:1810.04152).

Rejected-alternative references, for completeness: Li, Akbar & Oliva, "ACFlow: Flow Models for Arbitrary Conditional Likelihoods," ICML 2020 (arXiv:1909.06319); Hoogeboom et al., "Autoregressive Diffusion Models," ICLR 2022 (arXiv:2110.02037); Uria, Murray & Larochelle, "A Deep and Tractable Density Estimator" (order-agnostic NADE), ICML 2014 (arXiv:1310.1757); Peharz et al., "Einsum Networks," ICML 2020 (arXiv:2004.06231) for the exact-marginal circuit route.

One transparency note: these citations are from my training knowledge rather than freshly verified links, and this literature is stable enough that they should be accurate — but if any arXiv ID fails to resolve, the author/title/venue strings will get you there. If you tell me your data modality (tabular, image, time series) and scale, I can make the encoder/decoder choices and mask-sampling scheme more specific.

## User:

> 7/21/2026 10:45:22

So in my specific case, I am constrained to latent z∼N(μ, Σ), with full covariance matrix Σ (maybe it can be structured, maybe not, later on)

For the decoder (z -> y), I was considering some model that allows for component wise interaction, but from your comment it seems this doesn't work?

one architecture I was also considering is a separable, i.e. component-wise normalizing flow. This of course works and is marginalizable, but not very expressive.

## Assistant:

> 7/21/2026 10:46:21

> Reconciled component-wise interactions with marginalizability through structured decoders.
>
> - Reconciled component-wise interactions with marginalizability through structured decoders.
> - **Done**

Good news on both counts: the Gaussian constraint is essentially free, and component-wise interactions in the decoder *do* work — the earlier restriction is narrower than it sounded. Let me sharpen where the actual line is.

## Where the factorization constraint actually bites

Write the decoder as two stages: a parameter network θ(z) = (θ₁(z), …, θₙ(z)) and a likelihood q(y|z) = ∏ᵢ q(yᵢ | θᵢ(z)). The constraint only lives in the **second** stage. The parameter network can be as entangled as you like — shared trunk, attention across output heads, θᵢ depending on all of z jointly — because marginalization is an integral over y_M, not over z. Component interactions that happen *before the noise is injected* are unrestricted. What breaks closed-form marginals is coupling *in the noise*: a RealNVP-style flow mixing y-coordinates after sampling, or an autoregressive decoder q(yᵢ|y_<ᵢ, z) (which marginalizes only over orderings/prefixes).

And even that statement has an important exception: you don't need conditional *independence*, you need conditional distributions **closed under marginalization**. That opens up strictly more expressive decoders than the factorized one, and pairs beautifully with your Gaussian latent:

**Option A — full/structured-covariance Gaussian decoder.** q(y|z) = 𝒩(y; μ(z), Σ_y(z)). Gaussians marginalize by subsetting: q(y_O|z) = 𝒩(y_O; μ_O(z), Σ_y(z)_{OO}), exactly. So a decoder with full cross-component *noise* correlation is perfectly marginalizable. To keep it cheap and stable, parameterize Σ_y(z) = W(z)W(z)ᵀ + diag(d(z)) with W(z) ∈ ℝⁿˣᵏ, k ≪ n — a conditional factor-analysis head. Log-density on any subset costs O(|O|k² + k³) via Woodbury/matrix-determinant-lemma, so partial observations are actually *cheaper* than full ones.

**Option B — your separable flow, upgraded to a Gaussian copula decoder.** Here's the fix for "separable works but isn't expressive": the reason your element-wise flow feels weak is that you're presumably applying it to independent noise. Instead apply it to *correlated* Gaussian noise:

$$x \sim \mathcal{N}\big(\mu(z), \Sigma_y(z)\big), \qquad y_i = f_i(x_i;\, z)$$

with each fᵢ an element-wise monotone flow (rational-quadratic splines conditioned on z are the natural choice). Marginalization still works, because subsetting commutes with element-wise transformation: drop the missing coordinates of x, then

$$q(y_O \mid z) = \mathcal{N}\big(f^{-1}(y_O); \mu_O(z), \Sigma_{OO}(z)\big) \prod_{i \in O} \left| \frac{\partial f_i^{-1}(y_i)}{\partial y_i} \right|$$

This is exactly a conditional Gaussian copula: the flows shape arbitrary per-coordinate marginals (multimodal, heavy-tailed, bounded support — whatever splines can do), and Σ_y(z) carries cross-component dependence in the noise, on top of whatever dependence z already induces. It strictly contains Option A and the plain factorized decoder as special cases, costs one extra Jacobian term per observed coordinate, and every marginal is still closed-form. Given your setup, this is what I'd build. (You can push further to any conditional family closed under marginalization — Student-t with shared dof for heavier joint tails, mixtures of such Gaussians via a small discrete latent — the bound survives all of it since Jensen only needs q(y_O|z) evaluable.)

## The general principle, stated once

There's a clean way to see why none of this is really a restriction: **any noise coupling can be traded for latent dimensions.** The low-rank Gaussian decoder above is literally y = μ(z) + W(z)ε + noise with ε ∼ 𝒩(0, I_k) — i.e., it's the same model as augmenting the latent to (z, ε) with a purely factorized decoder. Conditional factorization doesn't shrink the model class; it dictates *where dependencies must be parked* — in the latent or in a marginalization-closed noise family, never in an unmarginalizable transform. Since your constraint is "z is Gaussian," appending auxiliary Gaussian coordinates keeps you inside the constraint, which is convenient: your high-dimensional-latent premise and the tractability requirement are pulling in the same direction rather than fighting.

## On the Gaussian latent itself

Two remarks. First, if the decoder is a flexible neural net, a full-covariance *prior* 𝒩(μ, Σ) adds nothing over 𝒩(0, I): write z = μ + Lz̃ with LLᵀ = Σ and absorb the affine map into the decoder's first layer. So full Σ in the prior only earns its O(N²)–O(N³) cost if (a) the decoder is deliberately constrained (e.g., you want interpretable/linear structure so Σ carries real modeling content), or (b) Σ has meaningful structure you want to learn or read off — Kronecker for grid-organized latents, banded/Markov for temporal latents, low-rank+diagonal generically. Otherwise spend the capacity elsewhere.

Second, where full covariance genuinely *does* pay: the **encoder posterior** q(z|y_O). With a fixed Gaussian prior and a factorized-ish decoder, the true posterior over z is generally correlated, and a diagonal q(z|y_O) leaves a fat KL gap in your bound. A full or low-rank-plus-diagonal Cholesky parameterization of the posterior covariance (mask-aware, as before) is one of the cheapest bound-tightening moves available, and with IWAE-K on top the remaining gap shrinks further.

So the concrete revision of the earlier recommendation, under your constraints: Gaussian prior (identity is fine unless Σ-structure is itself of interest), Gaussian-copula decoder — joint trunk θ(z), per-coordinate spline flows, low-rank+diagonal conditional noise covariance — and a full-covariance mask-aware Gaussian encoder, trained with the MIWAE bound. Every ingredient keeps −log q(y_O) upper-bounded in closed form for arbitrary O, and the expressivity you were worried about losing gets rerouted through θ(z), the copula covariance, and the per-coordinate flows rather than lost.

Worth knowing that the copula-decoder idea has precedent if you want prior art to lean on: Gaussian-copula latent variable models go back to the copula-VAE line (e.g., Suh & Choi, "Gaussian Copula Variational Autoencoders," arXiv:1604.04960; Tagasovska et al., "Copulas as High-Dimensional Generative Models," NeurIPS 2019, arXiv:1906.05423) — same caveat as before that these are from memory, but title+authors will resolve them.

## User:

> 7/21/2026 10:52:21

Hm, the modelled distribution shouldn't be restricted to gaussian. I was hoping for a construction like so:

latent distribution: z ∼ N(μ, Σ)
predicted distributions: y = ϕ(z), follows q(y∣z)

(i.e. sampling via zₖ∼N(μ, Σ), yₖ = ϕ(zₖ))

-log q(y_O∣z)  is intractable, but we have encoder ψ, and can give upper bound on -log q(y_O∣z)

Here, e.g. ψ could be the  separable normalizing flow model?

## Assistant:

> 7/21/2026 10:53:36

> Reconciled deterministic decoders with variational bounds on marginals.
>
> - Reconciled deterministic decoders with variational bounds on marginals.
> - **Done**

Yes — this construction exists and works, but there's one structural requirement on ϕ that makes or breaks it, so let me state the setup precisely. (Small notation fix first: with a deterministic decoder, q(y|z) is a delta function, so I'll read your "-log q(y_O|z)" as the marginal −log q(y_O), which is the intractable object.)

## The requirement on ϕ

For an *arbitrary* smooth surjection ϕ: ℝᴺ → ℝⁿ, the pushforward density is the fiber integral from my first reply — p(z) over ϕ⁻¹(y) weighted by the Jacobian pseudo-determinant — and there is no known tractable variational upper bound for that: you'd need to parameterize distributions *on the fiber* and evaluate its surface measure, which is hopeless for a generic network. What makes the problem tractable is giving ϕ the structure

$$\phi = \pi \circ g,$$

where g: ℝᴺ → ℝᴺ is an invertible flow and π drops the last N−n coordinates. Then the *joint* density of w = g(z) = (y, u) is exact by change of variables, q_w(y,u) = p_z(g⁻¹(y,u)) |det J_{g⁻¹}(y,u)|, and only the marginalization over u needs variational treatment. This is exactly the augmented-flow / SurVAE-slice construction — your proposal is that model, and the "encoder" ψ is its stochastic right-inverse. Crucially, this structure is *not* the expressivity bottleneck you were worried about: **g itself can be a fully coupled, non-separable flow** (coupling layers, autoregressive, splines — anything with tractable inverse and Jacobian), because we never marginalize over w-coordinates analytically. Your Gaussian constraint on z is also cost-free here: 𝒩(μ, Σ) is an affine pushforward of 𝒩(0, I), and the affine map folds into g's first layer, so full Σ is representable without ever materializing it.

## The bounds

Fully observed:

$$-\log q(y) \;\le\; \mathbb{E}_{u \sim \psi(u|y)}\Big[-\log q_w(y, u) + \log \psi(u|y)\Big],$$

gap = KL(ψ(u|y) ‖ q_w(u|y)). And now the part that matters for your hard constraint — partial observation y = (y_O, y_M). Even though g couples all y-coordinates (so no closed-form q(y_O|z) exists), the bound survives by **moving y_M to the variational side**, exactly as I sketched at the end of the flow discussion earlier: treat (y_M, u) jointly as the unobserved block,

$$-\log q(y_O) \;\le\; \mathbb{E}_{(y_M, u) \sim \psi(\cdot|y_O)}\Big[-\log q_w(y_O, y_M, u) + \log \psi(y_M, u \mid y_O)\Big].$$

This is a valid upper bound for every mask, all masks refer to the *same* joint q_w (so your bounds are mutually consistent by construction, unlike ACFlow-style trained conditionals), and IWAE-K tightens it with the usual monotonicity. Sampling ψ(y_M, u|y_O) also gives you imputation for free.

## Where ψ = separable flow fits, and where it strains

Your instinct to use the separable flow as ψ rather than as the decoder is exactly right — that's the correct home for it. ψ needs tractable sampling *and* density evaluation of a conditional distribution, and a per-coordinate spline flow conditioned on (y_O, mask) via a set-encoder context is cheap and valid. But notice what the partial-observation bound demands of ψ: it must approximate q_w(y_M, u | y_O), i.e., **the model's entire predictive distribution over missing coordinates now lives on the variational side**. This is the structural trade against the factorized-decoder VAE from before: there, q(y_O|z) was exact and only z was variational; here, the joint over (y_M, u) is variational, and a separable ψ assumes conditional independence of all missing coordinates given the observed ones. If missing coordinates are strongly dependent given y_O — the typical case with big masks — a separable ψ leaves a fat KL gap precisely on the marginal bounds you care about. So: start separable as a baseline, but budget for upgrading ψ to a conditional coupling or autoregressive flow over (y_M, u); since ψ is only ever evaluated/sampled (never inverted analytically against data), even an autoregressive ψ costs you nothing structurally. A useful diagnostic is the variance of the IWAE importance weights per mask size — exploding variance flags where separability is failing.

Two design notes. First, order the flow g so that the y-block carries semantically "observable" coordinates and u genuinely behaves as latent augmentation — in practice this just means the data enters g's y-slots directly, which the training objective enforces anyway. Second, this whole construction is the same mathematics as variational dequantization (Ho et al., Flow++, ICML 2019, arXiv:1902.00275), with ANF/VFlow (arXiv:2002.07101, arXiv:2002.09741) and SurVAE Flows (arXiv:2007.02731) as the direct references, and MIWAE-style masking layered on top for the marginal bounds.

The honest comparison to keep in view: this route buys you a deterministic, invertible-up-to-projection decoder and exact joint densities on (y, u), at the price of pushing all missing-data structure into ψ; the copula-decoder VAE from before buys exact closed-form q(y_O|z) at the price of a stochastic decoder. If your application genuinely requires y = ϕ(z) deterministic — e.g., you want to reuse ϕ as a simulator or need exact reconstruction — this is the right architecture. If determinism was incidental, the previous recommendation still gives tighter marginal bounds for the same compute, because less of the model lives in the variational gap.

## User:

> 7/21/2026 12:15:44

Ok, let's make it even more concrete: my application is irregular time series forecasting with missing values. We assume missing values are MAR. (or even MCAR if needed). I want to build a kalman filter inspired model like so:

1. have a high dimensional latent space Z = ℝᴺ, and a lower dimensional data space Y=ℝⁿ
2. zₜ ∼ N(μₜ, Σₜ) is the latent gaussian state, θₜ = (μₜ, Σₜ) its parameters
3. between observations, this state evolves according to a linear ODE / SDE
4. at an (possibly sparse) observation y_obs, we need to be able to update the latent state: θₜ⁺ =  update(y_obs, θₜ⁻).
5. the model must provide a sample function, that allows time-marginal sampling. i.e. given target time t, observation history H, and target mask m∈\{0, 1\}ⁿ, we can draw samples y_obs where only the values given by the mask are observed.
6. the model must provide a lower bound for the marginal log-likelihood p(y_obs∣H)

For the decoder, I like the setup with ϕ = π∘g, chaining a normalizing flow g:ℝᴺ -> ℝᴺ with a trivial projection π that drops the last N-n coordinates. and if we want to make marginal samples, thanks to MAR assumption, sampling sparse observation just means dropping the unobserved values using the given mask.

The open questions for me are still: how precisely do I compute the log_prob bound (maybe we could express that with pseudo-code?) and how do I do the state update?

My idea for the state update is something like this: we could consider functional like:

J(θ) = -log q(y_obs∣θ) + λ KL( N(θ) || N(θ⁻) )

and using our upper bound, or maybe the stochastic inverse of the projection layer, derive a version of this that has a closed form / tractable argmin.

For instance, in the fully observed case, if we had N=n, then -log q(y_obs∣θ) ∝ N(ϕ⁻¹(y_obs), θ), and θ⁺ = \argmin_θ J(θ) can be computed in closed form.

Please explore this idea, and variations of it, and give your best recommendation. Then, give a summary of your findings and write up a concise pseudocode

## Assistant:

> 7/21/2026 12:19:21

> Synthesized continuous-discrete filtering with flow decoders and variational updates.
>
> - Synthesized continuous-discrete filtering with flow decoders and variational updates.
> - **Done**

This lands on solid ground: what you're describing is a **continuous-discrete Kalman filter whose measurement model is a flow**, and each of your open questions has a clean answer once one structural ingredient is added. Close neighbors in the literature you should know about: the Normalizing Kalman Filter (de Bézenac et al., NeurIPS 2020 — LGSSM latent + flow emission, the N = n case of your model), KVAE (Fraccaro et al., 2017 — exact latent KF + learned emission), CRU (Schirmer et al., ICML 2022 — continuous-discrete KF in latent space for irregular time series), and GRU-ODE-Bayes / latent ODEs. Your proposal is essentially "NKF with an overcomplete flow," which none of these do — the gap is real, and it's fillable.

## 1. The latent dynamics are the easy part

For dz = (Az + b)dt + L dW, the predict step over a gap Δ is exact and Gaussian:

$$\mu^- = \Phi_\Delta\,\mu + \beta_\Delta, \qquad \Sigma^- = \Phi_\Delta\, \Sigma\, \Phi_\Delta^\top + Q_\Delta, \qquad \Phi_\Delta = e^{A\Delta}$$

with Q_Δ = ∫₀^Δ e^{As}LLᵀe^{Aᵀs}ds computable via Van Loan's block-matrix-exponential trick (expm of [[A, LLᵀ],[0, −Aᵀ]]Δ gives Φ and Q simultaneously). Two practical notes: parameterize A stably (e.g., block-diagonal 2×2 damped oscillators, CRU-style), which makes propagation O(N) and gives a stationary prior N(μ∞, Σ∞) that your forecasts revert to over long gaps — exactly the right inductive bias for sparse data; and precompute the eigendecomposition once per batch so irregular Δ's cost nothing extra.

## 2. Your J(θ): diagnosis and repair

Your functional is nearly right, but the likelihood term is the wrong one, for two reasons. First, −log q(y_obs|θ) is the *marginal* NLL — the fiber integral — so putting it inside an argmin is circular: the update would require the very quantity you're trying to bound. Second, even where it's tractable, minimizing the marginal NLL over θ is an empirical-Bayes move (fitting the prior to the datum), not conditioning; it double-counts the observation.

The repair is a one-word change with a classical justification. Zellner's identity: exact Bayesian conditioning is the solution of

$$q^* = \arg\min_{q}\; \big\{\, \mathbb{E}_{q(z)}\big[-\log p(y_{\text{obs}}\mid z)\big] + \mathrm{KL}\big(q \,\|\, \mathcal{N}(\theta^-)\big) \big\}$$

— i.e., replace the marginal NLL with the **expected conditional NLL**, keep your KL exactly as written, set λ = 1. Restricting q to Gaussians N(θ) turns this into variational Gaussian assumed-density filtering; λ ≠ 1 is a tempered/generalized-Bayes update (legitimate, and useful for outlier robustness — your trust-region instinct survives as a knob rather than a necessity). And your N = n sanity check is recovered: there the conditional collapses onto x = g⁻¹(y) and the update concentrates at x, as it should.

One obstruction remains: with a *deterministic* decoder, log p(y|z) is −∞ off the fiber, so the expectation is degenerate. Hence the single structural addition I recommend:

**Add (small, learned) observation noise:** y_obs = h(z) + r, r ∼ N(0, R), with h(z) = π(g(z)). This (a) makes the Zellner functional finite, (b) is honest for real sensor data anyway, (c) can be driven small during training if the data is effectively noiseless, and (d) — the payoff — makes the argmin **closed form after linearization**. Linearizing h around a point ẑ, the Gaussian-restricted minimizer of the functional is exactly the EKF update; re-linearizing at the new mean and repeating is the iterated EKF, which is Gauss–Newton on the MAP objective ½‖y − h(z)‖²_{R⁻¹} + ½‖z − μ⁻‖²_{(Σ⁻)⁻¹} (Bell & Cathey, 1993). So: your `update(y_obs, θ⁻) = argmin J` idea is realized as **1–3 closed-form Kalman steps**. Partial observation is trivial — select the observed rows of h, its Jacobian, and R; MAR/MCAR justifies conditioning on values only and ignoring the mask mechanism. The Jacobian H = S_m ∂g/∂z|rows 1..n is available by n (or |O|) vector-Jacobian products through the flow; if that's ever unstable, swap EKF for a UKF/sigma-point update — same Gaussian ADF, no derivatives, at 2N+1 decoder evaluations.

There is a noise-free alternative — Design 2 — that keeps ϕ strictly deterministic: condition in w-space using the stochastic inverse ψ(y_M, u | y_O) from the previous turn, pull samples back through g⁻¹, and moment-match a Gaussian in z (importance-weighted ADF). It's viable and I'll note where it slots into the pseudocode, but the update is sampling-based rather than closed form, and its bound quality leans entirely on ψ. My recommendation is the R > 0 design as the primary model, with Design 2 as an ablation.

## 3. The bound

Here is the pleasant surprise: **the filter update is the variational posterior** — no learned encoder needed. For any Gaussian q(z), regardless of how crudely it was obtained,

$$\log p(y_O \mid H) \;\ge\; \mathbb{E}_{q(z)}\big[\log \mathcal{N}(y_O;\, h_O(z),\, R_O)\big] \;-\; \mathrm{KL}\big(q(z)\,\|\,\mathcal{N}(\mu^-, \Sigma^-)\big)$$

where N(μ⁻, Σ⁻) is the SDE-propagated predictive at the observation time. Use q = N(μ⁺, Σ⁺) from the iEKF — since the iEKF approximately minimizes exactly this functional, it's the right q, and validity of the bound doesn't depend on the approximation being good, only tightness does. KL is closed form; the expectation is estimated with S reparameterized samples (unbiased); IWAE-K with weights w = N(y_O|h(z))N(z|θ⁻)/q(z) tightens it. Two honesty flags: (i) summing per-step bounds over a sequence treats each step's Gaussian belief as the true predictive — the standard ADF/prequential caveat shared by NKF, KVAE, CRU; the fully rigorous sequence bound replaces KL(q_k ‖ N(θ_k⁻)) with 𝔼_{q_{k−1}}[KL(q_k ‖ p(z_k|z_{k−1}))], which is *also* closed form because the transition is linear-Gaussian — cheap insurance if a reviewer asks; (ii) this is a bound on the noisy-observation likelihood; as R → 0 it degrades gracefully toward the deterministic model, and for continuous data with any real measurement error this is the quantity you want anyway. (Design 2's exact-observation bound, if you need it: −log q(y_O|H) ≤ 𝔼_ψ[−log N(g⁻¹(y_O, y_M, u); θ⁻) − log|det J_{g⁻¹}| + log ψ(y_M, u|y_O)].)

Sampling (your point 5) is untouched by any of this: propagate θ to target time t, draw z, push through g, project, add r (or not, reporting the noiseless h(z)), apply the mask.

## 4. Pseudocode

```python
# Parameters: flow g (invertible, R^N -> R^N), dynamics (A, b, L),
#             obs noise R (n x n diag, learned), initial state (mu0, Sig0).
# h(z) = g(z)[:n]  — decoder = flow then projection.

def predict(mu, Sig, dt):                       # exact, closed form
    Phi, Q, beta = vanloan_expm(A, L@L.T, b, dt)   # or eig-based, O(N) if A block-diag
    return Phi @ mu + beta, Phi @ Sig @ Phi.T + Q

def update(mu_m, Sig_m, y, m, iters=3):         # iterated EKF = argmin of repaired J
    S = rows(eye(n), m)                         # mask-selection matrix
    z = mu_m
    for _ in range(iters):
        H  = S @ jac_rows(g, z)[:n]             # |O| x N, via VJPs through the flow
        e  = y[m] - S @ h(z) - H @ (mu_m - z)   # iEKF innovation (Gauss-Newton)
        C  = H @ Sig_m @ H.T + S @ R @ S.T
        K  = Sig_m @ H.T @ inv(C)
        z  = mu_m + K @ e                       # re-linearization point
    mu_p  = z
    Sig_p = (I - K@H) @ Sig_m @ (I - K@H).T + K @ (S@R@S.T) @ K.T   # Joseph form
    return mu_p, Sig_p
    # Design-2 alternative: sample (y_M,u)~psi(.|y_O), z_s = g_inv(y_O,y_M,u),
    # importance-weight by N(z_s; mu_m,Sig_m)|det J_ginv| / psi, moment-match -> (mu_p,Sig_p)

def log_prob_bound(mu_m, Sig_m, y, m, S_samp=16):   # lower bound on log p(y_O | H)
    mu_p, Sig_p = update(mu_m, Sig_m, y, m)
    zs  = mu_p + chol(Sig_p) @ randn(N, S_samp)     # reparameterized
    ll  = mean_s( logN(y[m]; select(h(z_s), m), R[m,m]) )
    kl  = KL_gauss(mu_p, Sig_p, mu_m, Sig_m)        # closed form
    return ll - kl, (mu_p, Sig_p)
    # IWAE-K: logmeanexp_s[ logN(y[m];h(z_s)[m],R) + logN(z_s;th_m) - logN(z_s;th_p) ]

def sample(theta, t_now, t_target, mask):
    mu_t, Sig_t = predict(*theta, t_target - t_now)
    z = mu_t + chol(Sig_t) @ randn(N)
    return select(h(z), mask)                   # (+ noise ~ N(0,R[m,m]) if modeling r)

def run(times, ys, masks):                      # filtering / training loop
    th, t, total = (mu0, Sig0), t0, 0.0
    for (tk, yk, mk) in zip(times, ys, masks):
        th_m   = predict(*th, tk - t)
        bnd, th = log_prob_bound(*th_m, yk, mk)     # bound AND update in one pass
        total += bnd; t = tk
    return total                                # maximize over g, A, b, L, R, mu0, Sig0
```

## Summary

Latent linear SDE gives exact Gaussian prediction over irregular gaps via matrix exponentials (stable block-diagonal A recommended; long-gap forecasts revert to the stationary prior). Your update functional J is the right shape but needs the marginal NLL replaced by the **expected conditional NLL**, which by Zellner's identity makes argmin J *exact Bayes* at λ = 1, and — after adding small learned observation noise R and linearizing the flow measurement h = π∘g — makes the argmin the **iterated EKF: closed form, mask-native, 1–3 steps**. The same functional evaluated at the updated Gaussian *is* the ELBO, so the filter doubles as the variational posterior: you get a valid lower bound on log p(y_O|H) per observation with no learned encoder, tightenable by IWAE, with the standard ADF caveat when summing over a sequence (closed-form rigorous fix available since transitions are linear-Gaussian). Sampling at arbitrary times/masks is a predict → draw → flow → project → mask pipeline. The fully deterministic-decoder variant (condition in w-space via ψ, moment-match back to z) remains available as Design 2, but trades the closed-form update for a sampling-based one.

Sources for the new components: Särkkä, *Bayesian Filtering and Smoothing* (CUP 2013) — continuous-discrete EKF/UKF, matrix-fraction propagation; Van Loan, "Computing Integrals Involving the Matrix Exponential," IEEE TAC 1978; Bell & Cathey, "The Iterated Kalman Filter Update as a Gauss–Newton Method," IEEE TAC 1993; Zellner, "Optimal Information Processing and Bayes's Theorem," Am. Stat. 1988; Knoblauch, Jewson & Damoulas, "Generalized Variational Inference," arXiv:1904.02063 (the λ ≠ 1 case); Khan & Lin, "Conjugate-Computation Variational Inference," AISTATS 2017, arXiv:1703.04265 (natural-gradient refinement of the update if you want to tighten beyond iEKF); de Bézenac et al., "Normalizing Kalman Filters for Multivariate Time Series Analysis," NeurIPS 2020; Fraccaro et al., "KVAE," NeurIPS 2017, arXiv:1710.05741; Schirmer et al., "Continuous Recurrent Units," ICML 2022, arXiv:2111.11344; De Brouwer et al., "GRU-ODE-Bayes," NeurIPS 2019, arXiv:1905.12374; Rubanova et al., "Latent ODEs for Irregularly-Sampled Time Series," NeurIPS 2019, arXiv:1907.03907. Same caveat as before — cited from memory, but author/title/venue will resolve them.

## User:

> 7/21/2026 17:23:29

please express the update function in formulas so I can better follow it

## Assistant:

> 7/21/2026 17:23:54

## Setup and notation

State prior at the observation time (after the SDE predict step):

$$z \sim \mathcal{N}(\mu^-, \Sigma^-), \qquad z \in \mathbb{R}^N$$

Observation model, with mask-selection matrix $S_m \in \{0,1\}^{|O| \times n}$ that keeps the observed rows:

$$y_O = S_m\, h(z) + r, \qquad h(z) = \pi\big(g(z)\big) = g(z)_{1:n}, \qquad r \sim \mathcal{N}(0,\, R_O), \quad R_O = S_m R S_m^\top$$

The update solves the MAP / variational objective (the repaired J from before):

$$z^\star = \arg\min_z \; \underbrace{\tfrac{1}{2}\,\big\|y_O - S_m h(z)\big\|^2_{R_O^{-1}}}_{\text{data fit}} \;+\; \underbrace{\tfrac{1}{2}\,\big\|z - \mu^-\big\|^2_{(\Sigma^-)^{-1}}}_{\text{prior / trust region}}$$

where $\|v\|^2_M = v^\top M v$. This is nonlinear least squares because $h$ contains the flow; the iterated EKF below is exactly Gauss–Newton applied to it.

## One iteration, in full

Initialize the linearization point at the prior mean: $\hat z^{(0)} = \mu^-$. For $j = 0, 1, \dots, J-1$:

**Step 1 — Linearize the measurement at $\hat z^{(j)}$:**

$$H^{(j)} = S_m \,\frac{\partial h}{\partial z}\Big|_{\hat z^{(j)}} \;\in\; \mathbb{R}^{|O| \times N}$$

i.e. the observed rows of the flow's Jacobian, obtained by $|O|$ vector–Jacobian products through $g$. The linearized model is $y_O \approx S_m h(\hat z^{(j)}) + H^{(j)}(z - \hat z^{(j)}) + r$.

**Step 2 — Innovation (the iEKF form, note the extra term):**

$$e^{(j)} = y_O - S_m h(\hat z^{(j)}) - H^{(j)}\big(\mu^- - \hat z^{(j)}\big)$$

The third term is what distinguishes the *iterated* EKF from naively re-running a standard EKF: it re-expresses the residual relative to the prior mean under the current linearization. At $j=0$ it vanishes (since $\hat z^{(0)} = \mu^-$) and you recover the ordinary EKF innovation $y_O - S_m h(\mu^-)$.

**Step 3 — Innovation covariance and Kalman gain:**

$$C^{(j)} = H^{(j)} \Sigma^- H^{(j)\top} + R_O \;\in\; \mathbb{R}^{|O|\times|O|}, \qquad K^{(j)} = \Sigma^- H^{(j)\top} \big(C^{(j)}\big)^{-1} \;\in\; \mathbb{R}^{N \times |O|}$$

Note $\Sigma^-$ (the prior covariance) appears here in every iteration — the iterations move the linearization point, not the prior.

**Step 4 — New linearization point:**

$$\hat z^{(j+1)} = \mu^- + K^{(j)} e^{(j)}$$

Iterate $J \in \{1,2,3\}$ times ($J=1$ = plain EKF; convergence is typically immediate when $R$ is not tiny relative to the flow's curvature).

## Final posterior

With $\hat z = \hat z^{(J)}$, $H = H^{(J-1)}$, $K = K^{(J-1)}$:

$$\boxed{\;\mu^+ = \hat z\;}$$

$$\boxed{\;\Sigma^+ = \big(I - K H\big)\, \Sigma^- \big(I - K H\big)^\top + K\, R_O\, K^\top\;}$$

The second line is the Joseph form — algebraically equal to the shorter $(I - KH)\Sigma^-$ but guaranteed symmetric PSD under floating point, which matters when this covariance immediately feeds the next matrix-exponential predict step. The updated belief is

$$q(z \mid y_O, H) = \mathcal{N}\big(z;\; \mu^+, \Sigma^+\big),$$

and this pair $(\mu^+, \Sigma^+)$ is what enters the ELBO of `log_prob_bound` as the variational posterior.

## Equivalent information-form view (useful for intuition)

Gauss–Newton on the objective above can also be written as: solve, at each iteration,

$$\Big[(\Sigma^-)^{-1} + H^{(j)\top} R_O^{-1} H^{(j)}\Big]\big(\hat z^{(j+1)} - \mu^-\big) = H^{(j)\top} R_O^{-1}\, e^{(j)}$$

so the posterior precision is prior precision plus data precision projected through the linearized decoder, $(\Sigma^+)^{-1} \approx (\Sigma^-)^{-1} + H^\top R_O^{-1} H$ — the textbook Bayesian linear-Gaussian update with $H$ standing in for the flow. The gain form in Steps 3–4 is the same solution rearranged via Woodbury to invert an $|O| \times |O|$ matrix instead of an $N \times N$ one, which is why it's the right form computationally: sparse observations make $C$ tiny.

## Sanity checks

Three limits confirm it behaves as your original argmin-J sketch intended. (i) $N = n$, full observation, $R \to 0$: the data term pins $g(z) = y$, so $\mu^+ \to g^{-1}(y)$ — your closed-form special case. (ii) No observed coordinates ($|O| = 0$): $H$ is empty, $K = 0$, so $(\mu^+, \Sigma^+) = (\mu^-, \Sigma^-)$ — the update is a no-op and the SDE just keeps propagating, which is exactly what MAR permits. (iii) Linear $g$: one iteration is exact Bayes, zero gap in the bound.

## User:

> 7/22/2026 9:55:45

Regarding implementing this, I want to make use of the `torch.func` library, which has in recent version has improved a lot.

in that case, would you:

a) materialize H use torch.func.jacrev
b) compute Hμ and HL, where LLᵀ = Σ using torch.func.linearize / torhc.func.vjp
c) something else

## Assistant:

> 7/22/2026 9:56:47

> Weighed jacrev efficiency against matrix-free approaches for Jacobian computation.
>
> - Weighed jacrev efficiency against matrix-free approaches for Jacobian computation.
> - **Done**

Short answer: **(a), but in its surgical form — materialize only the |O| × N observed block of H via vmapped VJPs — and (b) is the wrong direction for your shapes.** Let me walk through the cost model, because it's the shapes that decide this.

## The cost asymmetry

The update needs three Jacobian-dependent quantities: the block $H = S_m \partial h/\partial z \in \mathbb{R}^{|O|\times N}$, the product $HL$ (for $C = (HL)(HL)^\top + R_O$ in square-root form, or $H\Sigma H^\top$ directly), and $H(\mu^- - \hat z)$. AD gives you two primitives: a JVP costs one forward pass and yields $Hv$ (one *column*-space contraction), a VJP costs one backward pass and yields $w^\top H$ (one *row*).

- **Option (b), $HL$ via JVPs:** $L$ has $N$ columns, so you need **N forward passes** (vmapped, but still N). With your regime $N \gg n \ge |O|$, this is the expensive direction. `torch.func.linearize` amortizes the primal trace when you push many JVPs through the *same* point, but it doesn't change the count, and the iEKF re-linearizes each iteration anyway, so the amortization buys little.
- **Option (a), $H$ via VJPs:** $H$ has only $|O| \le n$ rows, so **|O| backward passes** recovers the whole block; $HL$, $H\Sigma H^\top$, $H(\mu^- - \hat z)$, and the Joseph form are then plain matmuls. For, say, $N = 256$, $n = 10$: 10 backward passes vs 256 forward passes. Memory for $H$ itself is $|O| \times N$ floats — trivial.

So the decision rule is simply: **rows vs columns.** You want the side with fewer of them, and your whole architecture is built on $|O| \le n \ll N$. (If you ever inverted the regime — huge $n$, tiny $N$ — option (b) would win; that's not your model.)

## The recommended pattern

Don't call `jacrev` on the full $h$ and slice — differentiate the *masked* function directly, and reuse the forward pass for the primal value:

```python
import torch
from torch.func import vjp, vmap

def masked_meas(z, idx):                 # f: R^N -> R^{|O|}
    return g(z)[:n][idx]                 # observed coords of h(z)

def H_and_h(z, idx):
    hO, vjp_fn = vjp(lambda z_: masked_meas(z_, idx), z)
    E = torch.eye(len(idx), device=z.device, dtype=z.dtype)   # basis of output rows
    H = vmap(lambda e: vjp_fn(e)[0])(E)  # (|O|, N): one vmapped bwd pass per row
    return H, hO
```

This is exactly what `jacrev` does internally (`jacrev = vmap ∘ vjp`), but writing it out with `vjp` gets you `hO` and `H` from **one** forward trace, whereas a separate `h(z)` call plus `jacrev` would trace the flow twice per iteration. If you prefer the one-liner, `torch.func.jacrev(masked_meas, has_aux=...)` with the value returned as aux achieves the same; use the `chunk_size` argument if $|O| \times$ activation memory ever pinches (it won't at $n \sim 10$–100).

Then the iteration body is pure linear algebra, no further AD:

```python
A  = H @ Lm                              # Lm: chol(Sigma_minus), (N,N) -> A: (|O|,N)
C  = A @ A.T + R_O                       # square-root form of H Σ⁻ Hᵀ + R_O
e  = y_O - hO - H @ (mu_m - z_hat)       # iEKF innovation
K  = Lm @ torch.cholesky_solve(A, torch.linalg.cholesky(C)).T   # Σ⁻Hᵀ C⁻¹, no explicit inverse
z_hat = mu_m + K @ e
```

Batch over series/timesteps with an outer `vmap` (masks of different $|O|$ per element need padding to $n$ with zero rows in $S_m$ and huge entries in $R$ for padded slots — the gain for those rows then vanishes numerically — or bucketing by mask size; padding is simpler and correct).

## Three implementation notes that matter more than (a)-vs-(b)

**Differentiability through the update.** You train by backpropagating the ELBO through `update`, which means differentiating through `vjp`/`jacrev` — `torch.func` transforms compose with autograd, so this works and gives you the exact gradient of the unrolled Gauss–Newton (including the second-order terms from $\partial H/\partial\theta$). With $J \le 3$ iterations, unrolling is the right call — cheap, exact, stable. Two hygiene options if you see optimization noise: stop-gradient the linearization *point* $\hat z^{(j)}$ between iterations (keeps the update a fixed function of $(\theta^-, y_O)$ per iteration, standard iEKF-in-DL practice), or, if you later crank $J$ up, switch to an implicit-function-theorem gradient at the fixed point. Start with plain unrolling.

**Keep everything in square-root form.** Since the predict step gives you $\Sigma^-$ via Van Loan, carry its Cholesky $L^-$ and do the Joseph update as a QR decomposition of the stacked matrix $\begin{bmatrix} L^{-\top}(I - KH)^\top \\ R_O^{1/2\top} K^\top\end{bmatrix}$ — you get $L^+$ directly, PSD by construction, and it composes cleanly with the next `predict`. This is orthogonal to the AD question but will save you from the covariance-asymmetry bugs that otherwise dominate debugging time in learned Kalman filters.

**vmap compatibility of the flow.** The one real constraint option (a) imposes: $g$ must be traceable under `vmap`+`vjp` — coupling/spline layers are fine, but watch for in-place ops, `.item()` calls, or data-dependent Python control flow inside custom layers (masked autoregressive layers with cached permutations are a classic offender). If some layer resists, the fallback is a Python loop of $|O|$ `vjp_fn` calls — same math, minor overhead. And if flow curvature ever makes the EKF linearization itself the bottleneck (not the AD), remember the UKF variant needs **zero** Jacobians: $2N{+}1$ vmapped forward evaluations of $h$ through sigma points — in `torch.func` terms that's just `vmap(masked_meas)` over a $(2N{+}1, N)$ tensor, arguably the simplest code of all, at the price of more flow evaluations per update.

So, concretely: masked `vjp` + `vmap` for $H$ (your option (a), scoped to observed rows), matmuls for everything downstream, square-root Joseph via QR, unrolled differentiation, and `linearize` left on the shelf — its niche (many JVPs at one fixed point) doesn't match either the shape regime or the re-linearizing structure of the iEKF.

## User:

> 7/22/2026 9:57:57

because we use batched computations, we will actually never be able to materialize matrices of size |O|xN, since the missingness pattern may not be constant over batch elements. the problem instead will be tackled with masked computation

## Assistant:

> 7/22/2026 9:58:41

> Reconciled batched computation with variable missingness patterns through masking.
>
> - Reconciled batched computation with variable missingness patterns through masking.
> - **Done**

Right — with per-element masks under `vmap`, ragged $|O_b| \times N$ shapes are out, and the correct move is: **compute the full fixed-shape $H \in \mathbb{R}^{B \times n \times N}$ and push the mask into the linear algebra.** The good news is that the masked update can be made *exactly* equal to the ragged-slice update (not an approximation), if you mask in the right place. Here's the construction and the two numerical traps.

## Masked update that is exactly the sliced update

Let $M = \mathrm{diag}(m) \in \{0,1\}^{n\times n}$ per batch element. Define the masked quantities

$$\tilde H = M H, \qquad \tilde e = M\big(y - h(\hat z) - H(\mu^- - \hat z)\big), \qquad \tilde C = \tilde H\, \Sigma^-\, \tilde H^\top + M R M + (I - M)$$

and then run the *unmodified* formulas:

$$K = \Sigma^- \tilde H^\top \tilde C^{-1}, \qquad \hat z^{+} = \mu^- + K \tilde e, \qquad \Sigma^+ = (I - K\tilde H)\,\Sigma^-\,(I - K\tilde H)^\top + K (MRM + (I-M)) K^\top$$

Why this is exact, not a soft approximation: zeroing the missing rows of $H$ makes the corresponding *columns* of $\Sigma^- \tilde H^\top$ zero, and the $(I-M)$ identity filler makes $\tilde C$ **block-diagonal** in the (observed, missing) split — observed block $= H_O \Sigma^- H_O^\top + R_O$ exactly, missing block $= I$, zero cross-terms. So $\tilde C^{-1}$ decouples, the missing columns of $K$ are identically zero, $K\tilde e$ never touches missing entries of $y$, and $K(MRM + (I{-}M))K^\top = K_O R_O K_O^\top$. Every masked formula reduces algebraically to the $|O|$-sliced one; the missing coordinates ride along as inert identity blocks. The $|O|=0$ sanity check still holds: $\tilde H = 0 \Rightarrow K = 0 \Rightarrow$ no-op. Same trick applies to the square-root/QR Joseph variant — stack with $\tilde H$ and the filled $\tilde R^{1/2} = MR^{1/2}M + (I-M)$.

Two remarks on the filler. First, its scale is a *conditioning* choice, not a modeling one — anything strictly positive is exact; choose it near the typical scale of the observed diagonal of $\tilde C$ (e.g., $\mathrm{mean}(R_{ii})$ or just $1$ if you standardize your data) so the Cholesky of $\tilde C$ stays well-conditioned across mask patterns. Second, this is precisely the "inflate $R$ on missing rows" trick I mentioned for padding, but done with an exact identity filler rather than a huge-variance limit — no $10^{12}$'s in your covariance, no conditioning cliff.

## The two traps

**Trap 1 — NaN poisoning.** If missing entries of $y$ are stored as NaN, note that $0 \cdot \mathrm{NaN} = \mathrm{NaN}$: masking *after* computing $y - h(\hat z)$ does **not** save you, and worse, NaNs propagate into gradients through the un-taken branch. Sanitize first: `y = torch.nan_to_num(y, 0.0)`, then mask the residual. Same discipline in the ELBO: compute per-coordinate log-densities on sanitized values, multiply by the mask, sum — never index.

**Trap 2 — cost is now $n$, not $|O|$, backward passes.** Since the shape must be batch-uniform, you compute all $n$ rows of $H$ even for sparse observations. With $n \ll N$ that's the deal you already accepted, and it's still far cheaper than the $N$ forward passes of option (b). But note it makes the UKF alternative *relatively* more attractive than before: its $2N{+}1$ sigma-point evaluations were always mask-independent and batch-uniform, so it needed no redesign at all for this setting. The crossover is roughly $n$ backward passes vs $2N{+}1$ forward passes plus per-pass cost ratios — at $n \sim 10, N \sim 256$ the EKF still wins comfortably.

## Code sketch

```python
def masked_update(mu_m, L_m, y, mask, R_diag, iters=3, fill=1.0):
    # mu_m: (B,N)  L_m: (B,N,N) chol(Sigma-)  y,mask: (B,n)  R_diag: (n,)
    y = torch.nan_to_num(y, 0.0)
    z = mu_m
    for _ in range(iters):
        h_z, vjp_fn = vjp(h_batched, z)                    # h: (B,N)->(B,n), one trace
        H = vmap(vjp_fn, ...)  # -> (B,n,N) via basis vectors; fixed shape, vmap-safe
        Ht = mask[..., None] * H                           # zero missing rows
        e  = mask * (y - h_z - bmv(H, mu_m - z))           # masked iEKF innovation
        Rt = mask * R_diag + (1 - mask) * fill             # (B,n) diag of filled R
        A  = Ht @ L_m                                      # (B,n,N)
        C  = A @ A.mT + torch.diag_embed(Rt)               # block-diag by construction
        K  = (L_m @ A.mT) @ torch.cholesky_inverse(torch.linalg.cholesky(C))
        z  = mu_m + bmv(K, e)
    # Joseph in square-root form: QR of [ (I - K@Ht) @ L_m , K * sqrt(Rt) ] -> L_p
    return z, L_p
```

(`bmv` = batched mat-vec; the `H` line is the vmapped-VJP recipe from before, now over all $n$ basis vectors and the batch dimension jointly — fixed shapes throughout, so `torch.compile` will also be happy with it, which ragged slicing would have broken.)

The ELBO term changes in the same spirit: $\sum_i m_i \log\mathcal{N}(y_i;\, h_i(z_s),\, R_{ii})$, and the KL term is untouched since it lives entirely in $z$-space. Nothing about the bound's validity changes — masking rows of an exact computation is still exact, so this is purely an implementation-layer refactor, which is the nicest kind.

## User:

> 7/22/2026 11:14:51

One question about the general algorithm itself. In principle, the iEKF update looks like this, right? (I use Algorithm 7.9,  Bayesian Filtering and Smoothing, 2nd Edition by Simo Särkkä and Lennart Svensson as the reference)

```
for i in range(n_iter):
    # r = y - h(μ⁽ⁱ⁻¹⁾) - 𝐃h(μ⁽ⁱ⁻¹⁾)(μ₋ - μ⁽ⁱ⁻¹⁾)
    # S = 𝐃h(μ⁽ⁱ⁻¹⁾) Σ₋ 𝐃h(μ⁽ⁱ⁻¹⁾)ᵀ + R
    # K = Σ₋ 𝐃h(μ⁽ⁱ⁻¹⁾)ᵀ S⁻¹
    # μ⁽ⁱ⁾ = μ₋ + K r
    # Σ⁽ⁱ⁾ = Σ₋ - K S Kᵀ
    pass
```

does it really make sense to just feed μ⁽ⁱ⁻¹⁾ into the decoder `h` ? Afterall this is just somewhat arbitrary value.

One particular issue in my problem: I need to be able to model bimodal distributions, hence we need a non-linear decoder. Will this ansatz be suitable for that purpose?

as one demo dataset I have a bifurcation task where at the beginning the measurements come from a random walk. Then at some time t⁎  an onubserved switch is triggered that converts it into a biased random walk with 50% to be biased up and 50% to be biased down.

when the observation horizon ends before t⁎, the model should be able to predict the bimodal future, but the the observation horizon reaches sufficiently past t⁎, the model should have been able to detect which path was chosen and only predict unimodal distributions

## Assistant:

> 7/22/2026 11:16:10

> Reconciled iEKF convergence with nonlinear decoder bimodality handling.
>
> - Reconciled iEKF convergence with nonlinear decoder bimodality handling.
> - **Done**

## Is linearizing at μ⁽ⁱ⁻¹⁾ arbitrary? No — it's Gauss–Newton, and the fixed point is the MAP

The iterates in Algorithm 7.9 look ad hoc but aren't: as established earlier (Bell & Cathey), the sequence μ⁽⁰⁾, μ⁽¹⁾, … is exactly Gauss–Newton on

$$V(z) = \tfrac12\|y - h(z)\|^2_{R^{-1}} + \tfrac12\|z - \mu^-\|^2_{(\Sigma^-)^{-1}},$$

so μ⁽ⁱ⁻¹⁾ is not "some value being fed to h" — it's the **current best estimate of the posterior mode**, and the stationarity condition of the iteration, μ* = μ⁻ + K(μ*)[y − h(μ*) − H(μ*)(μ⁻ − μ*)], is precisely ∇V(μ*) = 0. On convergence you have linearized at the MAP itself, which is the single best linearization point available, and the final covariance Σ⁺ = Σ⁻ − K S Kᵀ = (Σ⁻¹₋ + HᵀR⁻¹H)⁻¹ is the **Laplace approximation with Gauss–Newton Hessian at the mode**. So the algorithm is coherent; i = 0 just initializes the mode search at the prior mean because it's the best guess before seeing the residual.

Two legitimate criticisms hide in your instinct, though. First, Gauss–Newton can overshoot when h is very curved (a flow can be) — the fix is a damped/line-search step, i.e. Levenberg–Marquardt on V, which costs nothing conceptually. Second, linearizing at a *point* is itself the approximation; the principled upgrade is **statistical linear regression**: choose (H, offset) to best fit h over the current *belief*, not at its mean — that's the iterated posterior linearization filter (IPLF; García-Fernández, Svensson & Särkkä, IEEE TSP 2015 — same book covers it), implemented with sigma points, and it degrades much more gracefully when the posterior is broad relative to h's curvature. Keep iEKF as default, IPLF as the upgrade path; both slot into your masked implementation unchanged.

## Bimodality: where it can and cannot live in this model

Now the important structural question. Separate three distributions:

**The predictive over y (forecasting) — bimodality is fully representable.** Your forecast at horizon t is the pushforward $g_\#\mathcal{N}(\mu_t, \Sigma_t)$ projected to y. A nonlinear flow can absolutely map one Gaussian onto a bimodal density — that's the basic expressivity fact flows are built on — so "Gaussian latent + nonlinear decoder" is *not* a unimodality restriction on forecasts. This is exactly the mechanism the Normalizing Kalman Filter relies on.

**The filtering belief over z — Gaussian by construction, and that's mostly fine here.** During the ambiguous phase the true z-posterior may be broad or even multimodal, and your Gaussian will cover it with one blob. The saving grace is a geometric fact specific to your decoder: since g is a diffeomorphism of ℝᴺ, the data-consistent set {z : h(z) ≈ y} is $g^{-1}(\{y\}\times\mathbb{R}^{N-n})$ — the image of a plane, hence **connected**. There are no disconnected preimage islands the Gaussian must bridge; multimodality in z can only arise from prior mass distributed along a *curved* fiber, which a broad Gaussian approximates tolerably and the pushforward through g can re-split into two y-modes. So a unimodal z-belief does **not** force a unimodal y-predictive.

**The MAP objective — this is the real risk.** When the belief straddles a "fold" of g (the region where g splits mass into two modes), V(z) can have two basins, and Gauss–Newton from μ⁻ converges to whichever basin the initialization favors — possibly the wrong one, after which the Laplace covariance will confidently underreport the discarded mode. This is the one place your skepticism about the linearization point has teeth.

## Your bifurcation task, mechanically

What the model must learn: the latent SDE carries a coordinate (call it the "switch direction") whose marginal variance grows through t*, and g must implement a fold — for z in the pre-switch region, y-increments decode near zero-bias; as the switch coordinate's magnitude grows, g maps positive/negative excursions to up/down-biased behavior. Then:

- **Horizon ends before t***: Σ_t at forecast times has spread across the fold → pushforward is bimodal. ✓ Representable.
- **Horizon extends past t***: each observed increment's likelihood is one-sided in the switch coordinate; successive iEKF updates accumulate innovation in the same direction, μ migrates into one basin, Σ contracts along that coordinate → pushforward collapses to the correct unimodal branch. ✓ This is exactly what the update does well, and note the prior/KL term controls *how fast* it commits — your λ (generalized-Bayes tempering, λ < 1) from earlier is the natural knob if collapse is too sluggish.
- **Horizon ends near t*** (few disambiguating steps): the danger zone. True belief: two basins with slightly unequal mass. Failure mode: iEKF commits to one basin per step, and the Gaussian can't represent "70/30." The predictive can still be bimodal if Σ stays broad across the fold, but mode *weights* will be distorted.

## Concrete hardening, in order of cost

1. **Multi-start the mode search** (nearly free): run Gauss–Newton from μ⁻ *and* from 2–4 samples of N(μ⁻, Σ⁻); keep the iterate with lowest V. Detects the two-basin situation; when basins tie, prefer larger Σ⁺ / the moment-matched option below.
2. **IPLF / sigma-point update instead of point linearization**: averages h over the belief, so a belief straddling the fold produces a flatter effective H and an honestly broad Σ⁺ instead of a confident wrong commitment. Also removes per-row VJPs (fits your masked batch code as vmapped forward passes).
3. **If mode weights near t* matter quantitatively: Gaussian-sum filter.** Maintain K weighted Gaussian components, update each with the same masked iEKF, reweight by each component's marginal-likelihood bound, prune/merge. Your ELBO survives — a mixture q still gives a valid lower bound since log q(z) is evaluable — and each component's dynamics remain your linear SDE, so the "Gaussian state" constraint is honored per-component. K = 2–4 suffices for a binary switch. (The full-Bayes version of this task is a switching LDS; the GSF is its filtering-side approximation that stays inside your architecture.)

My recommendation: build it with iEKF + multi-start first and *test on exactly your demo* — plot the pushforward predictive at horizons around t* and the learned fiber geometry (decode a grid in the switch-coordinate plane). The architecture can represent the right behavior; the empirical question is whether training discovers the fold, and that diagnostic plot will tell you immediately. If mode weights are off near the boundary, add IPLF, then GSF — each is a local change to `update` with the bound machinery untouched.

## User:

> 7/22/2026 11:20:21

Instead of this multi-start business, I just wonder whether one should do some form of stochastic Gauss Newton (analogously to SGD) in this case. To me, the single y-h(z) just seems like it shouldn't be meaningful. What should be meaningful is E_{u∼N(μ, Σ)} ||y-h(u)||

## Assistant:

> 7/22/2026 11:21:43

> Validated stochastic Gauss-Newton approach, reconciled with variational inference theory.
>
> - Validated stochastic Gauss-Newton approach, reconciled with variational inference theory.
> - **Done**

Your instinct is right, and it's worth making precise, because the objective you just wrote down — once you add the two terms it's missing — is not an analogue of SGD applied to filtering. It **is** variational inference, and it closes a loop in your architecture: it makes the update step directly minimize the same quantity you report as the bound.

## What the expected residual actually is

Take your proposal and complete it: don't just smooth the data term over a fixed Gaussian, but optimize over the Gaussian itself, with the prior and entropy included:

$$F(\mu, \Sigma) \;=\; \mathbb{E}_{u \sim \mathcal{N}(\mu,\Sigma)}\Big[\tfrac12\|y_O - h_O(u)\|^2_{R_O^{-1}}\Big] \;+\; \mathrm{KL}\big(\mathcal{N}(\mu,\Sigma)\,\|\,\mathcal{N}(\mu^-,\Sigma^-)\big) \;+\; \text{const}$$

This is exactly the negative of the per-step ELBO from `log_prob_bound`, and exactly the Zellner functional restricted to Gaussians. Minimizing it gives the best Gaussian in KL(q‖posterior) — so where iEKF computes a **Laplace** approximation (mode + curvature at a point), your proposal computes the **variational** Gaussian (fit in expectation over the belief). Three consequences fall out immediately. First, the conceptual answer to "why should h(μ⁽ⁱ⁻¹⁾) at a single point be meaningful": at an iEKF fixed point it's the MAP, so it *is* meaningful — but when the objective has structure at the scale of Σ (your fold), the expectation form is strictly more meaningful, and this is quantifiable: the MC-smoothed objective is the Gaussian convolution of V, which erases basins narrower than Σ — the graduated-optimization effect you're intuiting, and precisely the cure for the multi-start disease (spurious basins get averaged away rather than enumerated). Second, the missing terms matter: without the KL, minimizing E‖y − h(u)‖ over μ alone at fixed Σ is just loss smoothing, and Σ has no incentive to adapt; with them, Σ is a variational parameter and shrinks/broadens as the data warrants. Third — the nice closure — **the update that minimizes F is by definition the one that maximizes your reported per-step bound.** iEKF only approximately does this; your proposal does it directly.

## The algorithm: stochastic statistical linear regression

The clean way to implement it is to keep your Kalman code and change what "H" means. Given the current iterate q = N(m, P), compute the *statistical* linearization of h over q instead of the point Jacobian:

$$\bar{H} = \mathbb{E}_q\big[\partial h_O/\partial u\big], \qquad \bar{h} = \mathbb{E}_q[h_O(u)], \qquad \Omega = \mathrm{Cov}_q\big(h_O(u) - \bar{H}u\big)$$

and run the standard update against the prior with two substitutions, $H \to \bar H$ and $R_O \to R_O + \Omega$:

$$C = \bar H \Sigma^- \bar H^\top + R_O + \Omega, \quad K = \Sigma^- \bar H^\top C^{-1}, \quad m^+ = \mu^- + K\big(y_O - \bar h - \bar H(\mu^- - m)\big), \quad P^+ = \Sigma^- - K C K^\top$$

iterated to a fixed point, with damping ρ < 1 on the iterates if needed. With sigma-point quadrature for the expectations this is exactly the IPLF I flagged as the upgrade path; with **Monte Carlo via reparameterization** — u_s = m + L_P ε_s, S ∼ 4–16 samples — it is the "stochastic Gauss–Newton" you're proposing, and the fixed point is a stationary point of F (this is also equivalent to natural-gradient Gaussian VI in the Khan–Lin CVI sense, with $\mathbb{E}[\bar H^\top R^{-1}\bar H]$ as the Gauss–Newton Hessian estimate). Note what Ω does at your bifurcation: when q straddles the fold, h is badly approximated by any single linear map, Ω blows up, the effective measurement noise inflates, and the filter **honestly refuses to over-commit** — Σ⁺ stays broad across the fold instead of collapsing into one basin with false confidence. That's the failure mode of point-linearized iEKF fixed structurally rather than by restarts.

Two estimator choices, with a genuine trade: (a) Jacobian form, $\bar H \approx \frac1S\sum_s \partial h/\partial u|_{u_s}$ — S × n backward passes through the flow, low variance; (b) derivative-free form via Stein's identity, valid because q is Gaussian: $\bar H = \mathrm{Cov}_q(h(u), u)\,P^{-1}$, estimated from the same forward samples used for $\bar h$ and Ω — **zero backward passes**, higher variance. Start with (a) at small S; (b) is attractive if flow VJPs ever dominate cost. Either way, use **common random numbers**: freeze ε₁:S across the inner iterations (and use reparameterized gradients through them for training), which turns the update into a deterministic, differentiable map given the seed and kills most of the iteration noise that plain "stochastic GN" would suffer. Everything remains mask-compatible — mask $\bar H$'s rows, fill C's missing block with identity exactly as before; Ω is computed on observed rows only.

## What it fixes, and the one thing it doesn't

Fixed: sensitivity to the linearization point; spurious local basins (smoothed away); overconfident collapse at folds (Ω-inflation); and the update now optimizes the very bound you report, so the bound gets tighter for free. Not fixed: when the two basins are well-separated and deep, F itself is still optimized by a *single* Gaussian, and reverse-KL is mode-seeking — the variational optimum will eventually commit to the larger-mass mode rather than represent 70/30. That's not a defect of the optimizer; it's the representational ceiling of one Gaussian. So the layering stands: MC-SLR update as your default (replacing both plain iEKF and the multi-start hack), and the Gaussian-sum filter remains the answer if calibrated mode *weights* near t* are a hard requirement — with the pleasant note that each GSF component can itself use this same variational update, and the component reweighting uses each component's F as its bound.

In your codebase this is a small diff to `masked_update`: replace the per-iteration `vjp`-Jacobian at z with S vmapped sample Jacobians (or the Stein covariance), add the Ω term to C, keep the QR/Joseph square-root form. Reference trail for the pieces: García-Fernández, Svensson & Särkkä, "Posterior Linearization Filter" (IEEE TSP 2015) and its iterated/convergence analysis; Khan & Lin, CVI (AISTATS 2017) for the natural-gradient-VI equivalence; Opper & Archambeau, "The Variational Gaussian Approximation Revisited" (Neural Comp. 2009) for the E[∇h]/Stein identities; Mobahi & Fisher for the graduated-optimization/Gaussian-smoothing view — same from-memory caveat as always.

## User:

> 7/23/2026 10:48:09

I spend some time thinking about and reviewing our proposal / setup here, and I think the most sensible approach is to frame it in the language of the SurVAE paper: our decoder is a normalizing flow combined with a Tensor Slice Operator. I found their repository on github and this is how they implement it:

```
import torch
from survae.utils import sum_except_batch
from survae.distributions import ConditionalDistribution
from survae.transforms.surjections import Surjection

class Slice(Surjection):
    '''
    A simple slice layer which factors out some elements and returns
    the remaining elements for further transformation.
    This is useful for constructing multi-scale architectures [1].

    References:
        [1] Density estimation using Real NVP,
            Dinh et al., 2017, https://arxiv.org/abs/1605.08803
    '''

    stochastic_forward = False

    def __init__(self, decoder, num_keep, dim=1):
        super(Slice, self).__init__()
        assert dim >= 1
        self.decoder = decoder
        self.dim = dim
        self.num_keep = num_keep
        self.cond = isinstance(self.decoder, ConditionalDistribution)

    def split_input(self, input):
        split_proportions = (self.num_keep, input.shape[self.dim] - self.num_keep)
        return torch.split(input, split_proportions, dim=self.dim)

    def forward(self, x):
        z, x2 = self.split_input(x)
        if self.cond: ldj = self.decoder.log_prob(x2, context=z)
        else:         ldj = self.decoder.log_prob(x2)
        return z, ldj

    def inverse(self, z):
        if self.cond: x2 = self.decoder.sample(context=z)
        else:         x2 = self.decoder.sample(num_samples=z.shape[0])
        x = torch.cat([z, x2], dim=self.dim)
        return x
```

And it is typically used with a normal distribution as the decoder.

With this in mind, can you go over our conversation so far and summarize

1. The proposed architecture
2. How we estimate / bound the log-likelihood
3. How we perform the state update

## Assistant:

> 7/23/2026 10:49:42

> Reconciled model architecture with SurVAE framework conventions.
>
> - Reconciled model architecture with SurVAE framework conventions.
> - **Done**

The SurVAE framing is the right unifying language, but there's one orientation subtlety in that code snippet worth pinning down first, because it determines whether the likelihood is exact or a bound — and it reconciles two designs we've been carrying in parallel.

## Orientation: your component is Slice read in the generative direction

SurVAE's convention: `forward` is the inference direction (data → latent). The `Slice` class you found is an *inference surjection* — deterministic drop going data → latent, stochastic fill-in (`decoder.sample`) going latent → data — and in that orientation its likelihood contribution `ldj = log decoder.log_prob(x2 | z)` is **exact** (zero bound gap), because the model is *defined* so that the dropped coordinates are generated by that decoder. That's the multi-scale RealNVP use case.

Our model runs the slice the other way: the deterministic drop happens in the **generative** direction (latent w = (y, u) → keep y), which in SurVAE's taxonomy is the mirror surjection — their *augment* layer, the one underlying ANF/VFlow, with `stochastic_forward = True` in the inference direction: given y, sample u ∼ ψ(u|y), concatenate, continue through g⁻¹. In this orientation the likelihood contribution is **not exact**: the conditional of u given y is already fixed by the flow-plus-prior (q_w(u|y)), so ψ is an approximation to it, and the contribution −log ψ(u|y) yields an ELBO with gap KL(ψ(u|y) ‖ q_w(u|y)). Same code shape — the `decoder` slot of the Slice class is exactly our stochastic right-inverse ψ — but the exactness flips because in our model the dropped dimensions aren't free to be modeled; they're constrained by the Gaussian state.

One more reconciliation that emerged over the conversation: an explicit ψ in w-space (SurVAE-literal, our "Design 2") and a Gaussian variational posterior in z-space (the filter update) are two parameterizations of the *same* variational object — a z-space Gaussian q(z|y_O) pushed through g induces a particular ψ(u|y). Our final design uses the z-space parameterization because it's the one with closed-form structure; the SurVAE view tells you what it's implicitly doing on the w-side.

## 1. The architecture

State-space model with a flow observation head, in five pieces:

**Latent state.** z_t ∈ ℝᴺ, Gaussian belief N(μ_t, Σ_t) maintained in square-root form (Cholesky factors throughout).

**Dynamics.** Linear SDE dz = (Az + b)dt + L dW, with A parameterized stably (block-diagonal damped-oscillator blocks). Predict over an irregular gap Δ is exact and closed form via Van Loan's block matrix exponential: μ⁻ = Φ_Δμ + β_Δ, Σ⁻ = Φ_ΔΣΦ_Δᵀ + Q_Δ. Long gaps revert to the stationary prior.

**Decoder (the SurVAE part).** ϕ = π ∘ g: a full N-dimensional invertible flow g (coupling/spline layers — fully coupled, *not* separable; expressivity lives here), followed by the slice keeping the first n coordinates. Bimodal/complex predictive distributions over y arise as the pushforward of the Gaussian belief through g — the Gaussian latent is not a unimodality restriction on forecasts.

**Observation model.** y_O = S_m h(z) + r, h = π∘g, r ∼ N(0, R_O) with small learned diagonal R. The noise is the structural ingredient that makes the update closed-form-able and the Zellner functional finite; the strictly deterministic variant (R = 0, explicit ψ as the Slice decoder) remains Design 2.

**Masking.** Missingness handled by exact masked linear algebra: NaN-sanitize, zero masked rows of residual and Jacobian, identity-fill the missing block of the innovation covariance — algebraically identical to slicing to the |O| observed rows, but with fixed batch-uniform shapes (vmap/compile-safe).

## 2. Likelihood bound

Per observation, the filter posterior *is* the variational posterior — no learned encoder. With q = N(μ⁺, Σ⁺) from the update step and predictive prior N(μ⁻, Σ⁻):

$$\log p(y_O \mid H) \;\ge\; \mathbb{E}_{q(z)}\Big[\sum_{i \in O} \log \mathcal{N}\big(y_i;\, h_i(z),\, R_{ii}\big)\Big] \;-\; \mathrm{KL}\big(q \,\|\, \mathcal{N}(\mu^-, \Sigma^-)\big)$$

KL closed form; expectation by S reparameterized samples; validity holds for *any* Gaussian q, tightness is what the update optimizes. IWAE-K with weights N(y_O|h(z))N(z; θ⁻)/q(z) tightens monotonically. Training maximizes the sum of per-step bounds over the sequence (prequential/ADF caveat noted; the rigorous sequence bound swaps the KL for 𝔼_{q_{k−1}}[KL(q_k ‖ p(z_k|z_{k−1}))], also closed form since transitions are linear-Gaussian). Under MAR/MCAR, conditioning on observed values only is the correct target, and time-marginal masked sampling is predict → draw z → g → π → mask.

In SurVAE notation, the same bound for Design 2 reads: −log q(y_O) ≤ 𝔼_ψ[−log N(g⁻¹(y_O, y_M, u); μ⁻, Σ⁻) − log|det J_{g⁻¹}| + log ψ(y_M, u | y_O)] — the augment-surjection ELBO with missing coordinates joining the augmentation, and ψ literally instantiable as the `decoder` of a conditional Slice.

## 3. State update

The update is variational Gaussian inference on the Zellner functional — your J with the marginal NLL replaced by the expected conditional NLL, at which point argmin over Gaussians is (approximate) exact Bayes:

$$(\mu^+, \Sigma^+) = \arg\min_{\mu, \Sigma}\; \mathbb{E}_{\mathcal{N}(\mu,\Sigma)}\Big[\tfrac12\|y_O - h_O(z)\|^2_{R_O^{-1}}\Big] + \mathrm{KL}\big(\mathcal{N}(\mu,\Sigma) \,\|\, \mathcal{N}(\mu^-,\Sigma^-)\big)$$

— which is precisely the negative of the bound in §2, so the update and the reported likelihood optimize the same objective. Implementation ladder, all mask-compatible and all reducing to Kalman algebra:

**Base: iterated EKF** = Gauss–Newton on the MAP version. Per iteration: H from n vmapped VJPs through g (rows masked), iEKF innovation e = m ⊙ (y − h(ẑ) − H(μ⁻ − ẑ)), C = HΣ⁻Hᵀ + R̃ (identity-filled), gain K = Σ⁻HᵀC⁻¹, ẑ ← μ⁻ + Ke; 1–3 iterations; Joseph/QR square-root covariance; unrolled differentiation for training.

**Recommended: MC statistical linear regression** (your "stochastic Gauss–Newton," = IPLF with Monte Carlo, = natural-gradient Gaussian VI). Replace the point Jacobian with expectations over the current iterate: H̄ = 𝔼_q[∂h/∂z] (S sample-Jacobians, or derivative-free via Stein's identity), h̄ = 𝔼_q[h], and add the linearization-error covariance Ω = Cov_q(h − H̄z) to R. Common random numbers across iterations. This smooths spurious basins, and Ω inflates honestly when the belief straddles a fold of g — preventing overconfident mode commitment in the bifurcation regime.

**Extension if calibrated mode weights are required:** Gaussian-sum filter — K components, each with its own linear-SDE propagation and MC-SLR update, reweighted by per-component bounds; the mixture still yields a valid ELBO.

Edge behaviors verified: |O| = 0 → K = 0, pure propagation; linear g → one iteration is exact Bayes, zero gap; N = n, R → 0, full observation → μ⁺ → g⁻¹(y), recovering your original closed-form sanity check.

That's the full stack: SurVAE augment-slice decoder on top of a continuous-discrete Kalman filter, with the variational posterior, the state update, and the likelihood bound all being one object viewed three ways.

## User:

> 7/23/2026 11:21:19

You're right about the Augment / Slice part. the actual code for the augment is:

```
import torch
from survae.utils import sum_except_batch
from survae.distributions import ConditionalDistribution
from survae.transforms.surjections import Surjection

class Augment(Surjection):
    '''
    A simple augmentation layer which augments the input with additional elements.
    This is useful for constructing augmented normalizing flows [1, 2].

    References:
        [1] Augmented Normalizing Flows: Bridging the Gap Between Generative Flows and Latent Variable Models,
            Huang et al., 2020, https://arxiv.org/abs/2002.07101
        [2] VFlow: More Expressive Generative Flows with Variational Data Augmentation,
            Chen et al., 2020, https://arxiv.org/abs/2002.09741
    '''
    stochastic_forward = True

    def __init__(self, encoder, x_size, split_dim=1):
        super(Augment, self).__init__()
        assert split_dim >= 1
        self.encoder = encoder
        self.split_dim = split_dim
        self.x_size = x_size
        self.cond = isinstance(self.encoder, ConditionalDistribution)

    def split_z(self, z):
        split_proportions = (self.x_size, z.shape[self.split_dim] - self.x_size)
        return torch.split(z, split_proportions, dim=self.split_dim)

    def forward(self, x):
        if self.cond: z2, logqz2 = self.encoder.sample_with_log_prob(context=x)
        else:         z2, logqz2 = self.encoder.sample_with_log_prob(num_samples=x.shape[0])
        z = torch.cat([x, z2], dim=self.split_dim)
        ldj = -logqz2
        return z, ldj

    def inverse(self, z):
        x, z2 = self.split_z(z)
        return x
```

One thing though: I can't help but wonder how important the stochastic inverse map of this module is.

Working with the classical Kalman filter with missing values (Cipra et al.), one can interpret the state state update as performing an imputation based on the predicted correlation: missing values are reconstructed through $(HΣHᵀ + R)⁻¹(y-Hμ)$.

On the other hand, the "decoder" used in the Augment is often just a normal distribution, which seems rather weak? I guess we should maybe carefully distinguish two things:

1. the augmented state: z = (y, e)
2. the missing split y = (y_o, y_m)

and maybe we shouldn't just treat y_m as part of e ? because in our case, if we were to use this approach as is, we would need the decoder to consume the mask, and then produce samples from a gaussian with  the proper size.

So I wonder whether the decoder of the Augment layer shouldn't be something a bit more clever? at least for y_m part, wouldn't it make sense to reconstruct it (stochastically), using y_0 and the state (μ, Σ), like in the standard kalman filter with missing values?

## Assistant:

> 7/23/2026 11:22:31

> Reconciled Kalman filter imputation with learned augmentation encoders.
>
> - Reconciled Kalman filter imputation with learned augmentation encoders.
> - **Done**

You've put your finger on the exact right distinction, and the conclusion is satisfying: **in a state-space model, the Augment encoder shouldn't be a generic learned distribution at all — the model already determines what it must be, and the Kalman machinery already computes it.** The Cipra observation is the key. Let me separate the two splits cleanly and then build the "clever decoder" you're asking for.

## 1. Why y_M and e are categorically different augmentation slots

Write the full augmented variable as w = g(z) = (y_O, y_M, e) (coordinates reordered by the mask for clarity). The two unobserved blocks have entirely different epistemic status:

**e (the true augmentation)** carries no data semantics. It exists to give the flow room; the model is free to shape q_w(e | y) however training finds convenient. For such coordinates, a weak learned encoder — even a plain conditional Gaussian, as in the SurVAE examples — is defensible, because nothing pins down what e "should" be; the encoder and the flow co-adapt. This is why the ANF/VFlow papers get away with simple encoders.

**y_M is not augmentation.** Its conditional given y_O is *fully determined by the trained model*: through the shared state z (a latent random walk coordinate that explains y_O also predicts y_M) and through the observation noise. Treating y_M as if it were e — handing it to a free-form learned sampler, mask-shaped — throws away exactly the structure your model exists to capture, and (worse) lets the variational distribution contradict the model's own predictive q(y_M | y_O). Your instinct that this "seems rather weak" is precise: it's not weak in capacity, it's weak in *consistency* — nothing forces the learned ψ to agree with the model-induced conditional, and the ELBO gap is exactly that disagreement.

So yes: split ψ(y_M, e | y_O) by its two blocks, and for the y_M block, use the model, not a network.

## 2. The primary design already does this — the masked update *is* Cipra's imputation, generalized

Here's the pleasant realization: in the R > 0 design, you never needed a ψ on (y_M, e) at all, because the ELBO lives in z-space — and the imputation you're describing falls out of the masked update automatically. Look at what the update computes. The posterior N(μ⁺, Σ⁺) conditions on y_O only; the model's predictive over the missing block is then the pushforward

$$q(y_M \mid y_O, H) = \int \mathcal{N}\big(y_M;\, h_M(z),\, R_{MM}\big)\, \mathcal{N}(z; \mu^+, \Sigma^+)\, dz$$

and if you linearize h at μ⁺ this collapses to a Gaussian whose mean is

$$\hat y_M = h_M(\mu^-) + \underbrace{H_M \Sigma^- H_O^\top}_{\text{cross-covariance}} \big(H_O \Sigma^- H_O^\top + R_O\big)^{-1} \big(y_O - h_O(\mu^-)\big)$$

which is *literally* the Cipra formula you quoted — missing values reconstructed through the predicted cross-correlation times the whitened innovation — with H replaced by the flow's Jacobian rows and the correction applied in latent space first. The masked-linear-algebra trick from before (zero rows, identity fill) is the implementation of exactly this: the gain's observed columns update z, and z's correlations then carry the information into h_M. Nonlinearly (no linearization), the same object is available by sampling: z_s ∼ N(μ⁺, Σ⁺), y_M = h_M(z_s) + r_s — stochastic imputation whose spread honestly reflects both state uncertainty and noise, and which is bimodal when the belief straddles a fold. So for the recommended architecture, the answer to "how important is the stochastic inverse of the Augment module" is: **it's important, but it's not a modeling choice — it's derived**, and you already implemented it when you implemented `masked_update`.

## 3. Design 2: the "clever decoder," constructed rather than learned

If you do want the strictly deterministic decoder (SurVAE-literal, ψ required on the slice), your proposal is exactly right, and here's its concrete form. Linearize the pushforward of the predictive through g: with G = ∂g/∂z|_{μ⁻}, the w-space prior is approximately N(w̄, P) with w̄ = g(μ⁻), P = GΣ⁻Gᵀ. Partition rows into (O, M∪e) and apply **standard Gaussian conditioning in w-space**:

$$\psi_{\text{KF}}(y_M, e \mid y_O) = \mathcal{N}\Big(\bar w_{Me} + P_{Me,O}\, P_{OO}^{-1}\,(y_O - \bar w_O),\;\; P_{Me,Me} - P_{Me,O}\, P_{OO}^{-1}\, P_{O,Me}\Big)$$

This is a fully valid Augment `encoder`: it has exact `sample_with_log_prob` (it's a Gaussian whose parameters are *computed from* (μ⁻, Σ⁻, g) rather than stored in a network), it consumes the mask naturally (the partition), it handles the variable output size your snippet worries about, and — the point — it treats y_M via predicted correlations and e jointly and consistently, since both are just rows of the same conditioned Gaussian. It's the Cipra update transplanted to w-space. Then, because a single linearized Gaussian can't capture folds, add a **learned conditional flow on top, initialized to the identity**: ψ = flow(· ; context = y_O, mask, μ⁻, Σ⁻) ∘ ψ_KF. The constructed Gaussian does the heavy lifting (correlations, scale, location); the residual flow only learns the non-Gaussian correction. This is the standard "linear response as base distribution" pattern, and it converts the encoder from "weak and unconstrained" to "model-consistent with learnable slack."

## 4. The general principle: amortization vs. per-instance inference

What you've rediscovered is the dividing line between two inference regimes. Generic ANF *must* learn ψ because it has no per-datum machinery — ψ is amortized inference, fast but carrying an amortization gap. A filter has per-instance machinery: the iterated/variational update *optimizes* the posterior for each observation, so the induced ψ has no amortization gap at all — its only gaps are linearization (killed by the MC-SLR iterations) and the Gaussian family (killed, if needed, by the GSF mixture or the residual flow). The honest cost accounting: constructed-ψ pays Kalman iterations per step; learned-ψ pays a network forward pass. The hybrid worth knowing about if update cost ever bites: use a small learned encoder only as the *warm start* ẑ⁽⁰⁾ for the update iterations — amortized initialization, per-instance refinement, best of both.

So, amending the summary from last turn at one point: in the SurVAE decomposition of the architecture, the Augment layer's encoder is **not a free component of the model**. In the primary design it's implicit — the z-space filter posterior, with q(y_M|y_O) emerging as Cipra-style cross-covariance imputation through the flow. In Design 2 it's explicit but constructed — w-space Gaussian conditioning of the linearized predictive, with an identity-initialized flow as optional correction. Either way, the observation that the stock `Normal` encoder is "rather weak" is correct for y_M and harmless for e — and the fix is not a bigger network but plugging in the conditional your state-space model already defines.

## User:

> 7/23/2026 11:36:05

Hm, maybe it would be best to model this as 2 separate, subsequent slice/augment layers? or would that introduce additional stochastiticy?

## Assistant:

> 7/23/2026 11:36:48

> Validated sequential augmentation layers preserve expressiveness without extra stochasticity.
>
> - Validated sequential augmentation layers preserve expressiveness without extra stochasticity.
> - **Done**

Two layers is the right refactor — and the stochasticity question has a crisp answer: **splitting adds no extra gap and no extra estimator variance if the second layer conditions on the first's output; it adds a genuine, quantifiable gap if you make them independent.** The chain rule decides everything.

## The equivalence condition

The joint encoder factorizes as

$$\psi(y_M, e \mid y_O) \;=\; \psi_1(y_M \mid y_O)\;\psi_2(e \mid y_O, y_M),$$

and the two-layer ELBO contribution is $-\log\psi_1(y_M|y_O) - \log\psi_2(e|y_O, y_M)$, which sums to exactly $-\log$ of the joint. Sequential sampling of the two blocks is just ancestral sampling of the joint — the same random dimensions get sampled either way, so the number of stochastic draws, the bound value, and the MC variance are all identical to the one-layer version. Nothing about "two samplings instead of one" loosens anything; stochasticity is counted in dimensions, not in layer boundaries.

The one way to lose: if `Augment₂`'s encoder sees only $y_O$ (or only the deterministic context) and not the *sampled* $y_M$ from `Augment₁`, you've imposed the mean-field factorization $\psi_1(y_M|y_O)\psi_2(e|y_O)$, and the gap grows by exactly the conditional mutual information the model induces between $y_M$ and $e$ given $y_O$. Whether that's negligible depends on the trained flow — there's no a priori reason $e$ and $y_M$ decouple given $y_O$, since both are shaped by the same latent state. So: chain them, and the split is free.

## Why the split is actually *better*, not just harmless

The two layers now line up exactly with the epistemic distinction from last turn, and each gets the encoder type it deserves:

**Layer 1 — Impute-slice (mask-dependent, model-derived).** $\psi_1(y_M \mid y_O)$: the constructed Kalman conditional. From the linearized w-space predictive $\mathcal{N}(\bar w, P)$, marginalize out the $e$-rows (Gaussians marginalize by subsetting — free) and condition the $y_M$-rows on $y_O$:

$$\psi_1 = \mathcal{N}\big(\bar w_M + P_{MO}P_{OO}^{-1}(y_O - \bar w_O),\; P_{MM} - P_{MO}P_{OO}^{-1}P_{OM}\big)$$

— Cipra imputation, isolated in its own module. This layer owns all the mask logic: variable output size $|M|$, the $|M|=0$ no-op, NaN hygiene. Optional identity-initialized residual flow on top, as before.

**Layer 2 — Augment-e (fixed-size, learnable).** $\psi_2(e \mid y_O, y_M)$: after Layer 1 you hold a *complete* $y$, so this is a bog-standard SurVAE `Augment` with fixed dimensions and full context — the stock conditional-Gaussian (or small conditional flow) encoder is now in the one place where "weak but free-form" is actually appropriate, since $e$ has no data semantics to violate. The constructed conditioning is also available here ($P_{e,OM}P_{OM}^{-1}$ against the full $y$) as an initialization or base distribution, but it's optional rather than load-bearing.

The pipeline in the inference direction reads: $y_O \xrightarrow{\psi_1} (y_O, y_M) = y \xrightarrow{\psi_2} (y, e) = w \xrightarrow{g^{-1}} z$, with total surjection log-contribution $-\log\psi_1 - \log\psi_2$ and the flow's exact $\log|\det J_{g^{-1}}|$ on top. Each stage is separately testable — you can validate Layer 1's imputations against held-out masked values, and ablate Layer 2's encoder, independently.

Two engineering notes. First, ordering: $y_M$ before $e$ is the natural direction (Layer 2 then has fixed-size input and can be mask-agnostic); the reverse order is equally valid by the chain rule but forces the $e$-encoder to consume the mask, reimporting the ragged-shape problem you just escaped. Second, a small Rao–Blackwellization is available because $\psi_1$ is Gaussian with computed parameters: its entropy term in the ELBO is closed-form, so you can replace the sampled $-\log\psi_1(y_M^{(s)}|y_O)$ by its analytic expectation, shaving estimator variance at zero cost — a minor but free win from the split that the monolithic encoder wouldn't expose as cleanly.

The caveat to keep in view: all of this concerns Design 2 (deterministic decoder). In the primary R > 0 design the whole two-layer stack remains implicit — the z-space filter posterior induces both conditionals at once, and you'd only materialize $\psi_1$ when you explicitly want imputations, which the update already gives you as $h_M(z_s) + r_s$. So: adopt the two-layer decomposition as the SurVAE-facing architecture of Design 2, chained not parallel, with the constructed Gaussian in slot 1 and the learnable encoder in slot 2 — equivalence with the joint version is exact, and modularity, mask isolation, and the variance trick come along free.

## User:

> 7/23/2026 12:36:54

Please remind me of / summarize the main differences between design 1 and 2 again.

## Assistant:

> 7/23/2026 12:37:15

Here's the side-by-side. Both designs share the same skeleton — Gaussian latent state z ∈ ℝᴺ, linear SDE dynamics with exact closed-form predict over irregular gaps, and the flow-plus-slice decoder h = π ∘ g — and both give valid upper bounds on the marginal NLL −log p(y_O | H) for arbitrary masks. They differ in one structural choice, from which everything else follows.

## The one structural difference

**Design 1 (primary recommendation):** the observation is *noisy*: y_O = S_m h(z) + r, with r ∼ N(0, R_O), R a small learned diagonal. The decoder chain is deterministic, but the observation model is a density.

**Design 2 (SurVAE-literal):** the observation is *exact*: y = ϕ(z) = π(g(z)), fully deterministic, R ≡ 0. The likelihood of y_O is a genuine fiber integral with no noise to smooth it.

## What follows from it

**Where the variational approximation lives.** In Design 1, the variational object is a Gaussian q(z) in *latent* space; the observed data enters through an exact conditional density N(y_O; h_O(z), R_O), so nothing about the data side is approximated. In Design 2, the variational object is the stochastic right-inverse of the slice, ψ(y_M, e | y_O), living in *w-space* — the model's entire predictive over missing coordinates and augmentation sits on the variational side. As refined over the last turns, ψ is best built as two chained layers: an impute-slice ψ₁(y_M|y_O) constructed from Kalman/Cipra conditioning of the linearized w-space predictive (model-derived, not learned, with optional identity-initialized residual flow), then a standard Augment ψ₂(e|y_O, y_M) with a free-form learned encoder — the factorization being exactly gap-free as long as ψ₂ conditions on the sampled y_M.

**The state update.** Design 1: closed-form-able — iterated EKF / MC-statistical-linearization, 1–3 Kalman-algebra steps, mask-native, differentiable, with the update *being* the argmin of the same functional the bound reports (Zellner). This is the deal R > 0 buys. Design 2: sampling-based — draw (y_M, e) ∼ ψ, pull back z = g⁻¹(y_O, y_M, e), importance-weight, moment-match a Gaussian. No closed form; update quality leans on ψ.

**The bound.** Design 1: ELBO in z-space, 𝔼_q[log N(y_O; h_O(z), R_O)] − KL(q ‖ N(θ⁻)); gap = z-posterior approximation only, no amortization gap since the filter optimizes q per observation. Note it bounds the *noisy-observation* likelihood — the honest target for real sensor data, degrading gracefully as R → 0. Design 2: ELBO in w-space, 𝔼_ψ[−log N(g⁻¹(w); θ⁻) − log|det J_{g⁻¹}| + log ψ]; bounds the exact-observation likelihood; gap = KL(ψ ‖ true conditional), including any amortization gap of ψ's learned parts.

**Imputation of y_M.** Design 1: implicit and automatic — the masked update conditions z on y_O, and h_M(z_s) + r_s gives Cipra-style cross-covariance imputation through the flow, for free. Design 2: explicit — ψ₁ *is* the imputation module, materialized as an architectural component.

## When to pick which

Design 1 unless you have a specific reason: it has the closed-form update, the tighter effective bound (less lives in the variational gap), the simpler code path, and observation noise is physically honest anyway. Design 2 earns its keep when determinism of ϕ is itself a requirement — reusing ϕ as an exact simulator, exact reconstruction y = ϕ(z), or wanting the likelihood of the noise-free model per se — or as an ablation to quantify what R > 0 is buying you. The two are also not strangers: Design 1's filter posterior *induces* a particular ψ on the w-side, so Design 2 with constructed-ψ is essentially Design 1 viewed through the slice, minus the noise smoothing and the closed-form update.

Powered by Claude Exporter (https://www.ai-chat-exporter.net)
