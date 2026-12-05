# DuetServe: Harmonizing Prefill and Decode for LLM Serving via Adaptive GPU Multiplexing

Lei Gao¹, Chaoyi Jiang¹, Hossein Entezari Zarch¹, Daniel Wong², Mark D. Hill³, Murali Annavaram¹

- ¹ University of Southern California
- ² University of California, Riverside
- ³ University of Wisconsin–Madison

Correspondence to: Murali Annavaram <annavara@usc.edu>.

Proceedings of the 43rd International Conference on Machine Learning, Seoul, South Korea. PMLR 306, 2026. Copyright 2026 by the author(s).

## Abstract

Modern LLM serving systems must sustain high throughput while meeting strict latency SLOs across two distinct inference phases: compute-intensive prefill and memory-bound decode phases. Existing approaches either (1) aggregate both phases on shared GPUs, leading to interference between prefill and decode phases, which degrades Time-Between-Tokens (TBT); or (2) disaggregate the two phases across GPUs, improving latency but wasting resources through duplicated models and KV cache transfers. We present DuetServe, a unified LLM serving framework that achieves disaggregation-level isolation within a single GPU. DuetServe operates in aggregated mode by default and dynamically activates SM-level GPU spatial multiplexing when TBT degradation is predicted. Its key idea is to decouple prefill and decode execution only when needed through fine-grained, adaptive SM partitioning that provides phase isolation only when contention threatens latency service level objectives. DuetServe integrates (1) an attention-aware roofline model to forecast iteration latency, (2) a partitioning optimizer that selects the optimal SM split to maximize throughput under TBT constraints, and (3) an interruption-free execution engine that eliminates CPU–GPU synchronization overhead. Evaluations show that DuetServe improves total throughput by up to 1.3× while maintaining low generation latency compared to state-of-the-art frameworks.

## 1. Introduction

Large Language Models (LLMs) have unlocked unprecedented capabilities, powering applications such as conversational assistants (OpenAI et al., 2024a; Gemini-Team et al., 2024), creative content generation (OpenAI et al., 2024b; Liu et al., 2024), and autonomous agents (Li et al., 2023; Luo et al., 2025). User requests in these systems are served in real time by large GPU clusters in the cloud. As these systems scale to millions of concurrent sessions, ensuring efficient use of GPU resources while meeting strict Service Level Objectives (SLOs) for real-time responses becomes increasingly difficult—fast response times typically require over-provisioning system resources.

LLM inference is commonly divided into two phases with distinct resource profiles. The prefill phase encodes the input prompt in a single forward pass and is typically compute-bound, benefiting from large batches that saturate GPU streaming multiprocessors (SMs). The decode phase generates output tokens iteratively; each step repeatedly reads and writes the key–value (KV) cache, and thus decoding is often constrained by high-bandwidth memory (HBM) capacity and bandwidth. This phase asymmetry directly shapes two standard serving metrics: Time-to-First-Token (TTFT), largely determined by prefill, and Time-Between-Tokens (TBT), determined by decode. To improve request throughput and GPU utilization, modern frameworks adopt iteration-level scheduling such as continuous batching (Yu et al., 2022), which admits and removes requests at each decoding step so that requests with shorter outputs can complete without waiting for longer ones. However, inserting long prefills into an ongoing decode batch synchronously couples the two phases, which can severely inflate TBT and lead to SLO violations.

A prominent mitigation is chunked prefill (Agrawal et al., 2024b), which bounds per-iteration work using a token budget and schedules long prefills in smaller chunks. The token budget is commonly chosen to maximize linear-layer utilization (often at the “knee” of a roofline curve) and has increased substantially on newer GPUs (e.g., from 2K tokens on A100 to 8K tokens on H100). Yet, fully consuming a large budget can still yield long iteration latency, directly inflating decode TBT under synchronous execution, and the linear-layer-dominance assumption becomes increasingly inaccurate for long-context requests where attention and KV-cache access dominate latency (Section 3). As an alternative, prefill–decode disaggregation isolates the two phases on separate GPU clusters (Zhong et al., 2024; Patel et al., 2024; Qin et al., 2025), but it introduces KV-transfer and memory duplication overheads and can suffer from resource imbalance under time-varying traffic (e.g., excess prefill capacity under decode-heavy workloads, or the reverse). These limitations motivate an adaptive design that achieves disaggregation-like isolation only when needed, without permanently incurring disaggregation overhead.

We introduce DuetServe, an adaptive serving framework that operates in an aggregated mode by default and dynamically enables GPU spatial multiplexing when an SLO violation, particularly a TBT degradation, is predicted. The key idea of DuetServe is to decouple prefill and decode execution within a single GPU through fine-grained SM-level partitioning, providing phase isolation only when contention threatens latency SLOs. Leveraging modern GPU capabilities, the system logically partitions hardware resources within a single device by dividing GPU SMs into distinct, concurrently executing sets. These logical “sub-GPUs” isolate prefill and decode workloads during periods of interference and revert to fully shared execution when contention subsides, maintaining both high throughput and low latency.

Our contributions are as follows. DuetServe integrates three tightly coupled components, which we validate through a comprehensive evaluation: (1) an attention-aware roofline analytical model that predicts iteration latency based on operator-level compute and memory characteristics, allowing the scheduler to detect potential TBT violations in advance; (2) a dynamic GPU partitioning optimizer that determines the optimal allocation of SMs between prefill and decode to balance utilization and latency, activating GPU spatial multiplexing only when necessary; and (3) an interruption-free execution engine that employs look-ahead decode scheduling and asynchronous kernel dispatch to eliminate CPU–GPU synchronization overhead and ensure uninterrupted concurrent execution. (4) We evaluate DuetServe on Qwen3-8B and Qwen3-14B using three realistic workloads and show up to 1.3× total throughput improvement while maintaining low TBT latency compared to the state-of-the-art LLM serving frameworks.

## 2. Background

**LLM Inference Process.** Let $x \in \mathbb{R}^{s\times d}$ denote a single input request, where $s$ is the sequence length (i.e., the number of prompt tokens) and $d$ is the embedding dimension. The forward pass of a Transformer block in typical LLMs such as Qwen (Yang et al., 2025) and Llama (Grattafiori et al., 2024) can be expressed as:

```math
\begin{aligned}
Q &= xW_q,\quad K = xW_k,\quad V = xW_v, & W_{q,k,v} &\in \mathbb{R}^{d\times d},
\\ u &= \mathrm{Softmax}\!\left(QK^\top/\sqrt{d}\right)VW_o, & W_o &\in \mathbb{R}^{d\times d},
\\ v &= \mathrm{LayerNorm}(u+x;\gamma_1,\beta_1), & \gamma_1,\beta_1 &\in\mathbb{R}^{d},
\\ z &= \sigma(vW_1)W_2, & W_1,W_2^\top &\in\mathbb{R}^{d\times m},
\\ y &= \mathrm{LayerNorm}(z+u+x;\gamma_2,\beta_2), & \gamma_2,\beta_2 &\in\mathbb{R}^{d}.
\end{aligned}
```

During the prefill phase, the generated $K$ and $V$ matrices are stored in the KV cache. In the decode phase, the decoder layer processes one token at a time, with the input $x \in \mathbb{R}^{1\times d}$. The KV cache is updated by concatenating the newly computed key and value pairs with the existing ones before the attention operation. The rest of the operations in the decoding phase are identical to those in the prefill phase.

**GPU Spatial Multiplexing.** Modern GPUs expose massive parallelism through hundreds of SMs, which can be logically partitioned to support multi-tenant execution. Several mechanisms have been developed to enable such partitioning. Multi-Instance GPU (MIG) (NVIDIA, 2025e) statically divides a GPU into multiple isolated instances, each with dedicated compute and memory resources. Multi-Process Service (MPS) (NVIDIA, 2025f) supports coarse-grained spatial sharing by assigning fixed groups of SMs to different processes. However, these mechanisms cannot be applied within a single process, and the overhead of reconfiguring partitions is high, making them unsuitable for dynamic and heterogeneous workload patterns. GreenContext (NVIDIA, 2025d) introduces intra-process SM partitioning by allowing different kernels or streams within the same GPU context to execute concurrently on disjoint subsets of SMs. While it can be used for on-demand spatial multiplexing, fast reconfiguration requires pre-creating multiple contexts, leading to additional memory overhead and reduced flexibility.

In contrast, our approach achieves the same goal with minimal runtime overhead by directly controlling the number of SMs available to each kernel or stream at launch time. This is enabled by libsmctrl (Bakita & Anderson, 2023), a recently developed low-level library that allows selectively masking SMs visible to individual kernels or streams. Operating at the driver level, libsmctrl provides transparent and fine-grained control over GPU resource allocation without requiring any modification to the application or model code.

## 3. Motivation

**Chunked Prefill Limitations.** Sarathi-Serve (chunked prefill) (Agrawal et al., 2024b) assumes that linear layers dominate inference latency, and adopts a token-budget scheduler to bound per-iteration work. At each iteration, a fixed token budget is set. The scheduler first schedules as many decode requests as possible, where each scheduled decode request consumes one token from the budget. If any token budget remains, prefill requests are scheduled, and each prefill request consumes a number of tokens equal to its prompt length. If the remaining token budget is smaller than the prompt length, the prefill request is chunked to exactly fill the remaining budget. Because linear layers are agnostic to whether tokens originate from prefill or decode, the scheduler treats the total number of tokens as the primary determinant of compute load. The value of the token budget is chosen to maximize linear-layer utilization, typically at the “knee” of a roofline curve obtained by profiling a linear layer on the target GPU.

Figure 1(a) illustrates that the saturation point of a 4096 × 4096 linear layer shifts from around T = 2048 tokens on A100 to around T = 8192 tokens on H100, motivating larger default budgets (e.g., vLLM uses 2048 on A100 and 8192 on H100). However, using a budget of 8192 can still produce long per-iteration latency for end-to-end model execution: in Figure 1(b), prefill-only batches under the same 8192-token budget consistently exceed 180 ms. When such a batch is mixed with decode, the decode TBT is inflated to a similar level, violating a typical 100 ms TBT SLO (Agrawal et al., 2024b). Meeting the TBT constraint thus requires reducing the token budget, which improves latency but lowers linear-layer utilization and compromises throughput efficiency.

![Figure 1](duetserve-assets/figure-01.png)

**Figure 1.** (a) Linear layer benchmarking shows A100 and H100 saturate near 2K and 8K tokens. (b) Prefill latency under an 8K budget violates TBT SLOs despite full utilization. (c) Decode latency rises with longer contexts as KV cache grows even under the same budget.

**Observation 1:** Fully consuming the token budget can violate TBT SLOs despite full linear layer utilization, while reducing the token budget improves latency at the cost of throughput efficiency.

The second trend is that the linear layer may not always dominate model latency. Since the prefill attention operation cost grows quadratically with prompt length, the attention cost cannot be controlled under a fixed token budget. As shown in Figure 1(b), although all settings use the same token budget during prefill, in the last case with a single 8192-token prefill, the attention module accounts for approximately 25% of the total forward latency. The problem becomes more severe during the decode phase. Figure 1(c) shows profiling latency for decode-only batch execution. Although all settings use the same token budget of 8, they exhibit more than 4× latency variation as the context length increases. This occurs because attention latency scales with KV cache size, and KV cache reads dominate runtime as the context grows. As a result, a token-budget-based scheduler, which is derived to maximize the linear layer utilization, is sub-optimal as context length increases.

**Observation 2:** The token-budget-based scheduling policy ignores attention cost during both prefill and decode phases, failing to provide consistent TBT latency control.

**PD Disaggregation Limitations.** We benchmark both prefill-decode (PD) aggregated with chunked prefill (Agg-vLLM) and PD disaggregated (Disagg-Dynamo) systems using Qwen3-8B on two H100 GPUs (vLLM, 2025b; NVIDIA, 2025c). In the aggregated setup, both GPUs host identical model replicas under round-robin request dispatch with a token budget of 8192. In the disaggregated setup, we adopt a 1P+1D configuration, where one GPU handles all prefill operations and the other handles decode, fully isolating the two phases. The workload consists of 8000 input tokens and 200 output tokens per request, following the official vLLM disaggregation demo (LMCache, 2025). We vary the query-per-second (QPS) rate and measure TTFT, TBT, and total token throughput.

As shown in Figure 2, although TBT remains relatively stable in the disaggregated system as QPS increases, TTFT rises sharply when QPS > 4, whereas the aggregated system starts to saturate at QPS = 7. This trend aligns with the widening throughput gap, where Disagg-Dynamo achieves less than half the total tokens per second of Agg-vLLM. The root cause is resource imbalance: in the colocated setup, both GPUs execute prefill operations concurrently, effectively doubling prefill throughput. In contrast, the disaggregated setup dedicates only one GPU to prefill, making it the system bottleneck. As QPS increases, the prefill worker’s throughput lags behind that of the decode worker, resulting in overall system throughput degradation.

![Figure 2](duetserve-assets/figure-02.png)

**Figure 2.** Performance comparison between PD aggregated and disaggregated systems across varying QPS.

**Observation 3:** PD disaggregated systems satisfy the TBT SLO but underutilize GPUs, reducing overall request throughput.

**Opportunity.** Figure 3(a) shows the scaling of effective HBM bandwidth and FLOPs as the number of active Texture Processor Clusters (TPCs) increases on H100. Each TPC contains two SMs and serves as the smallest unit for SM partitioning. We measure the achieved throughput using cudaMemcpy and gemm microbenchmarks. The HBM bandwidth utilization rises super-linearly with the number of active SMs; for instance, 20% of SMs already achieve about 60% of peak bandwidth. In contrast, FLOPs scale roughly linearly with SM count, except for minor quantization effects from discrete TPC activation granularity.

Figures 3(b) and (c) compare end-to-end GPU utilization during prefill and decode. The compute-bound prefill phase saturates SM resources but leaves most HBM capacity underutilized. Conversely, the memory-bound decode phase exhibits the opposite trend: high HBM traffic with under-occupied SMs. This complementary behavior reveals an opportunity for resource co-execution, where compute-intensive and memory-intensive workloads can share SM and HBM resources more efficiently.

![Figure 3](duetserve-assets/figure-03.png)

**Figure 3.** (a) Profiled HBM bandwidth and FLOPs versus active TPCs. (b–c) Resource utilization during prefill and decode phases.

## 4. Method

Figure 4 presents an overview of DuetServe. At each iteration, the DuetServe scheduler begins with conventional chunked prefill scheduling. It first prioritizes ongoing decode requests, rescheduling them before admitting waiting prefill requests to fill the remaining token budget. If the remaining budget cannot accommodate an entire prompt, the scheduler automatically chunks the request and performs a partial prefill.

After this step, the scheduler evaluates whether the current batch risks violating the decode TBT SLO. Using the attention-aware roofline model (Section 4.1), it predicts the expected latency of the prefill-decode mixed batch. If the predicted latency exceeds the TBT bound, DuetServe proactively activates GPU spatial multiplexing (Section 4.2). The workload is then divided into two disjoint sets, a decode-only batch and a prefill-only batch, each assigned to a separate, non-overlapping SM partition for concurrent execution (Section 4.3). The core idea is to decouple decode from prefill computation, allowing decode kernels to progress independently without being blocked or synchronized at every Transformer layer.

![Figure 4](duetserve-assets/figure-04.png)

**Figure 4.** Overview of DuetServe.

### 4.1. Attention-Aware Roofline Analytical Modeling

To predict potential TBT violations and guide SM partitioning, DuetServe employs an attention-aware roofline model that estimates model forward latency based on operator, compute, and memory characteristics. Operators are categorized as token-level, sequence-level, or communication operators (Agrawal et al., 2024a).

**Token-Level Operators.** Token-level operators depend only on the total number of processed tokens (prefill plus decode) in the batch. These include linear projections, layer normalization, and activation functions. For the linear operator, given $n$ total tokens, embedding dimension $d$, linear input dimension $d_i$, output dimension $d_o$, and element size $b$, the operation and memory costs are

```math
F_{\mathrm{lin}} = 2nd_id_o,\qquad B_{\mathrm{lin}} = nd_ib + d_id_ob + nd_ob
```

The linear operator accounts for input, output, and full weight tensor movements. This formulation applies to QKV projection ($d_i = d_o = d$), output projection ($d_i = d_o = d$), gate-up projection ($d_i = d, d_o = m$), and down projection ($d_i = m, d_o = d$). Other token-level operators, such as layer normalization and activation functions, follow the same modeling approach with operator-specific FLOP and memory expressions. The latency of token-level operators in general is estimated as $t_{\mathrm{tok}} = \max(F_{\mathrm{tok}}/\Pi_{\mathrm{SM}}, B_{\mathrm{tok}}/\mathcal{B}_{\mathrm{HBM}})$, where $\Pi_{\mathrm{SM}}$ denotes the compute throughput of active SMs, and $\mathcal{B}_{\mathrm{HBM}}$ denotes the achievable HBM bandwidth of the active SMs.

**Sequence-Level Operators.** The attention operation depends on both query and key-value sequence lengths of each request within each batch. For number of attention heads $h_q$, key-value heads $h_{kv}$, and head dimension $d_h = d/h_q$, the per-request FLOPs and memory bytes are given by:

```math
\begin{aligned}
F_{\mathrm{attn/req}}(q,c) &= 4h_q q(q+c)d_h + 2h_q q(q+c),
\\ B_{\mathrm{attn/req}}(q,c) &= 2h_q qd_h b + 2h_{kv}(q+c)d_h b,
\end{aligned}
```

where $q$ denotes the number of scheduled query tokens and $c$ is the number of cached key-value tokens. The first term in $F_{\mathrm{attn/req}}$ accounts for the dominant matrix multiplication operations in query-key similarity computation and attention-value aggregation, while the second term represents element-wise softmax and scaling operations. The memory term $B_{\mathrm{attn/req}}$ includes reads and writes for query, key, value, and output tensors.

The estimator iterates over the batch, and applies the roofline model to compute attention latency of each request and aggregate the latency:

```math
t_{\mathrm{attn}} =
\sum_{r=1}^{|\mathcal{R}|} \max\!\left(
\frac{F_{\mathrm{attn/req}}(q_r,c_r)}{\Pi_{\mathrm{SM}}},
\frac{B_{\mathrm{attn/req}}(q_r,c_r)}{\mathcal{B}_{\mathrm{HBM}}}
\right),
```

where $|\mathcal{R}|$ is the number of scheduled requests, and $(q_r, c_r)$ represent the query and cached token lengths of request $r$.

This modeling is flexible and captures prefill ($q > 1, c = 0$), chunked prefill ($q > 1, c > 0$), and decode ($q = 1, c > 0$) attention operations for different types of requests.

**Communication Operators.** When scaling LLM serving across multiple GPUs within a single node, tensor parallelism is widely adopted due to its high efficiency. It requires inter-GPU communication for synchronizing the attention linear layer output $u$ and FFN output $z$ (Section 2). We model this communication cost using a ring AllReduce latency formulation:

```math
t_{\mathrm{allreduce}} = 2(N-1)\alpha
+ \frac{2(N-1)B_{\mathrm{lin\_o}}}{N\mathcal{B}_{\mathrm{NVLink}}}
+ \frac{N(N-1)B_{\mathrm{lin\_o}}}{\Pi_{\mathrm{SM}}},
```

where $N$ is the number of GPUs, $\alpha$ is the startup latency profiled for the specific GPU platform (e.g., 3 µs for H100), $`B_{\mathrm{lin\_o}}`$ is the linear operator’s output tensor size in bytes, and $\mathcal{B}_{\mathrm{NVLink}}$ denotes the aggregate unidirectional bandwidth of all NVLink connections on a GPU.

The first term captures the fixed startup cost of initiating communication, including link delay and synchronization overheads; the second term models the data transfer time constrained by NVLink bandwidth; and the third term accounts for the local reduction operations performed on each GPU. This formulation reflects the $2(N-1)$ communication rounds in a ring AllReduce protocol, consisting of a scatter-reduce phase followed by an all-gather phase, where each GPU exchanges partial results of size $`B_{\mathrm{lin\_o}}/N`$ with its two neighbors.

**Overall Estimation.** DuetServe estimates Transformer block latency by summing the compute and communication costs of all sub-operations. The total model latency is then approximated as: $t_{\mathrm{total}} = L\cdot t_{\mathrm{block}} + t_{\mathrm{cls}}$, where $L$ is the number of layers and $t_{\mathrm{cls}}$ is the latency of the final linear classifier, modeled as a linear operator with input dimension $d_i = d$ and output dimension $d_o = \text{vocab size}$.

### 4.2. GPU Partitioning Configuration Optimization

Once the roofline model predicts a TBT violation, DuetServe determines how to divide GPU resources between prefill and decode to maintain latency guarantees while maximizing overall throughput.

**Algorithm 1.** DuetServe Scheduling Algorithm

```text
 1: Input: Scheduled prefill and decode requests R_mixed,
           TBT SLO τ_TBT, total SM count S
 2: t_mixed(S) = f_roofline(R_mixed, Π_SM(S), ℬ_HBM(S))
 3: if t_mixed(S) ≤ τ_TBT then
 4:     GPU_temporal_sharing_execute(R_mixed, S)
 5: else
 6:     R_prefill, R_decode ← R_mixed
 7:     ρ* ← 0, C* ← ∅
 8:     for S_d in range(2, S + 1, 2) do
 9:         t_d(S_d) = f_roofline(R_decode, Π_SM(S_d), ℬ_HBM(S_d))
10:         if t_d(S_d) > τ_TBT then
11:             continue
12:         end if
13:         S_p ← S − S_d
14:         t_p(S_p) = f_roofline(R_prefill, Π_SM(S_p), ℬ_HBM(S_p))
15:         for k in (⌊t_p(S_p) / t_d(S_d)⌋, ⌊t_p(S_p) / t_d(S_d)⌋ + 1) do
16:             ρ ← (k T_decode + T_prefill) / max(k t_d(S_d), t_p(S_p))
17:             if ρ > ρ* then
18:                 ρ* ← ρ, C* ← (S_p, S_d, k)
19:             end if
20:         end for
21:     end for
22:     GPU_spatial_sharing_execute(R_prefill, R_decode, C*)
23: end if
```

At initialization, DuetServe profiles the achievable compute throughput $\Pi_{\mathrm{SM}}(S)$ and memory bandwidth $\mathcal{B}_{\mathrm{HBM}}(S)$ for each possible SM partition size $S$. For a candidate split assigning $S_d$ SMs to decode and $S_p = S-S_d$ SMs to prefill, the predicted latencies follow the roofline model:

```math
\begin{aligned}
t_p(S_p) &= f_{\mathrm{roofline}}\!\left(\mathcal{R}_{\mathrm{prefill}}, \Pi_{\mathrm{SM}}(S_p), \mathcal{B}_{\mathrm{HBM}}(S_p)\right),
\\ t_d(S_d) &= f_{\mathrm{roofline}}\!\left(\mathcal{R}_{\mathrm{decode}}, \Pi_{\mathrm{SM}}(S_d), \mathcal{B}_{\mathrm{HBM}}(S_d)\right).
\end{aligned}
```

When proactive SM partitioning is triggered, the decode TBT SLO is already at risk of violation, and the system typically operates in the regime where $t_p(S_p) > t_d(S_d)$. To mitigate idle periods and balance utilization, we execute $k$ decode steps on $S_d$ SMs while one prefill batch runs concurrently on $S_p$ SMs. The total latency of such a configuration is expressed as:

```math
t(S_p,S_d,k) = \max\!\left(k\,t_d(S_d),t_p(S_p)\right),
```

which indicates that residual compute bubbles may still occur on either the decode or prefill side, depending on the chosen configuration.

Let $T_{\mathrm{decode}}$ denote the number of tokens produced per decode step across the scheduled decode requests, and $T_{\mathrm{prefill}}$ denote the number of tokens in the scheduled prefill batch. The scheduler seeks the configuration $(S_p, S_d, k)$ that maximizes total token throughput under the latency constraint:

```math
\begin{aligned}
\max_{S_p,S_d,k}\quad &\frac{kT_{\mathrm{decode}}+T_{\mathrm{prefill}}}
{\max\!\left(k\,t_d(S_d),t_p(S_p)\right)}
\\ \text{s.t.}\quad &t_d(S_d) \le \tau_{\mathrm{TBT}},
\end{aligned}
```

where $\tau_{\mathrm{TBT}}$ is the predefined TBT latency bound.

Note that this optimization naturally favors allocating more SMs to the prefill task to reduce its latency while assigning the minimal SMs required for decode to just satisfy the TBT constraint, since prefill contributes more substantially to total throughput. In practice, the scheduler enumerates feasible values of $S_d$, discards configurations violating the TBT constraint, and calculates the throughput of each configuration to solve the optimization problem with negligible CPU overhead.

### 4.3. Interruption-Free Kernel Dispatching and Look-Ahead Decode Execution

To enable concurrent prefill and decode execution, DuetServe initializes two dedicated CUDA streams, one for decode and one for prefill. After determining the optimal SM partitioning configuration, the scheduler invokes libsmctrl to bind each stream to its designated SM region, ensuring that the two workloads execute independently without interference. GPU kernels for both batches are then dispatched concurrently by the CPU within their respective stream contexts.

To minimize CPU-side dispatch overhead, DuetServe leverages CUDA Graph capture for decode execution. During initialization, the system records the sequence of decode kernels into a reusable CUDA Graph (NVIDIA, 2025b), enabling efficient graph replay with negligible launch latency. Prefill execution, however, cannot be similarly captured because its attention kernels often exhibit dynamic tensor shapes and variable control flows (vLLM, 2025a). Consequently, prefill kernels are launched individually by the CPU, while decode kernels are launched collectively through the cached CUDA Graph. Since launching a CUDA Graph introduces less than 0.5 ms of overhead, compared to tens of milliseconds for prefill kernel dispatch, the scheduler always initiates decode execution first to prevent CPU-induced stalls, as shown in Figure 5.

![Figure 5](duetserve-assets/figure-05.png)

**Figure 5.** (Top) Conventional decoding incurs CPU–GPU stalls from per-step synchronization. (Bottom) Interruption-free kernel dispatching by scheduling multiple decoding steps in advance.

To further reduce synchronization overhead between consecutive decode steps, DuetServe introduces a look-ahead decode execution mechanism. In conventional decoding, each iteration involves CPU-side synchronization to sample tokens, filter completed requests, update KV cache mappings, and prepare input metadata for the next step. These operations create frequent CPU–GPU stalls that limit overlap with prefill. The look-ahead strategy eliminates these interruptions by preallocating multiple KV cache slots per request and preparing all metadata for $k$ future decode steps in advance. The CPU then launches $k$ pre-recorded CUDA Graphs consecutively without waiting for intermediate synchronization, allowing continuous GPU execution across multiple decode iterations.

## 5. Evaluation

### 5.1. Experimental Setup

**Testbed.** Experiments are conducted on a server equipped with a 96-core Intel Xeon Platinum 8480C CPU and two NVIDIA H100 GPUs (80 GB) connected via NVLink, running driver version 580.95.05 and CUDA 13.0. All experiments use PyTorch 2.8.0.

**Implementation.** We implement DuetServe from scratch with approximately 3,000 lines of Python code. The system integrates the libsmctrl CUDA library through a Python API to control GPU SM allocation per CUDA stream. It incorporates essential online serving optimizations, including paged KV cache management (Kwon et al., 2023), continuous batching (Yu et al., 2022), CUDA Graph capture and replay (NVIDIA, 2025b), torch.compile kernel fusion (PyTorch, 2025), and the FlashAttention-3 kernel (Shah et al., 2024). Tensor parallel inference is implemented using NCCL to handle inter-GPU communication.

**Models and Workloads.** We evaluate two representative LLMs: Qwen3-8B (TP = 1) and Qwen3-14B (TP = 2). Three real-world LLM serving traces are used as workloads: Azure Code (Microsoft, 2023), Azure Conversation (Microsoft, 2023), and Mooncake Conversation (Qin et al., 2025). These traces exhibit distinct usage patterns and token length distributions, summarized in Table 1. For Mooncake Conversation, we sample 1,000 requests due to the trace’s large scale. Following prior work (Yu et al., 2022; Kwon et al., 2023), we model request arrivals using a Poisson process to simulate realistic serving dynamics.

**Table 1.** Workload traces used for evaluations.

| Trace | # Requests | ISL | OSL |
| --- | ---: | ---: | ---: |
| Azure-Code | 19366 | 2047 | 28 |
| Azure-Conv | 8819 | 1155 | 211 |
| Mooncake | 1000 | 12035 | 343 |

**Baselines.** We compare DuetServe with four state-of-the-art LLM serving systems under both PD aggregation and PD disaggregation settings:

- vLLM (v0.10.1–v1): employs the default chunked prefill scheduler with a token budget of 8192 on H100.
- SGLang-Default (v0.5.0): employs a throughput-oriented scheduler that opportunistically executes prefill-only batches when sufficient GPU memory is available for several consecutive iterations, before switching to decode-only iterations to drain pending requests.
- SGLang-Chunked: configured with serving argument enable-mixed-chunk to enable the Sarathi-Serve chunked-prefill scheduler, using a token budget of 8192.
- Dynamo (v0.5.1) with vLLM backend: implements PD disaggregation in a 2-GPU setup, assigning one GPU to the prefill phase (1P) and the other to the decode phase (1D). KV cache transfer is managed via the NIXL library, optimized for P2P GPU communication.

All baselines employ consistent configurations for fair comparison: a maximum batch size of 1024, a GPU memory utilization ratio of 0.9, and FlashAttention-3 (Shah et al., 2024) as the attention backend.

**Metrics.** We report three key metrics: mean TTFT, mean TBT, and output request throughput. Throughput is defined as the total number of completed requests divided by the end-to-end serving duration, indicating the system’s maximum serving capacity. An efficient serving system should achieve low latency while sustaining high throughput under increasing request loads.

### 5.2. End-to-end Performance

As shown in Figure 6, across the three workloads using Qwen3-8B (TP = 1), DuetServe consistently achieves the lowest TBT and highest output request throughput. In Azure-Code, DuetServe maintains TBT below 150 ms at QPS = 16, whereas both vLLM and SGLang-Chunked exceed 200 ms. Notably, the SGLang-Default baseline exhibits unbounded TBT growth, surpassing 680 ms, as it repeatedly inserts prefill-only batches that interrupt decode generations. By prioritizing decode progress and executing prefill concurrently, DuetServe (13.57 req/s) achieves 1.1× higher throughput than SGLang-Default (12.43 req/s) at QPS = 16. Although DuetServe’s TTFT is slightly higher at light load, this reflects an intentional design trade-off: the system safeguards the decode TBT SLO while opportunistically advancing prefill using leftover GPU resources. Prefill latency, and consequently TTFT, can be relaxed under heavy workloads to favor decode responsiveness, improving steady-state throughput. Hence, modest TTFT fluctuations indicate that the GPU is fully utilized rather than inefficiently scheduled.

In Azure-Conv and Mooncake workloads, the same pattern persists. DuetServe bounds TTFT growth even beyond QPS = 15 and 3, respectively, demonstrating stronger queue stability and balanced SM utilization. More importantly, its TBT remains consistently lower than both vLLM and SGLang, achieving up to 1.3× higher output request throughput than vLLM at peak load in Mooncake. Specifically, vLLM reaches 2.14 req/s, while DuetServe sustains 2.72 req/s at QPS = 5. This improvement stems from DuetServe’s ability to execute decode steps independently of prefill synchronization, allowing requests to complete faster. While vLLM achieves the lowest TTFT at light load, DuetServe’s higher throughput and stable TBT under contention underscore its effectiveness in sustaining low-latency token generation under full GPU saturation.

![Figure 6](duetserve-assets/figure-06.png)

**Figure 6.** The end-to-end performance of different workloads with Qwen3-8B.

### 5.3. Multi-GPU Inference Performance

We extend the experiments to a multi-GPU environment. In the PD aggregated setting, we adopt a tensor parallelism (TP) degree of 2, evenly splitting model weights across two GPUs. Both vLLM and SGLang baselines use the same TP configuration for fair comparison. In the PD disaggregated setting, Dynamo assigns one GPU as the prefill worker and another as the decode worker (1P+1D). This 1P+1D split is dictated by our two-GPU testbed; with more GPUs, device-level disaggregation can adopt richer PD ratios (e.g., 2P+6D) but still partitions at whole-GPU granularity, whereas DuetServe partitions at the finer SM granularity (Appendix B).

As shown in Figure 7, DuetServe-TP2 achieves the second-lowest TBT while maintaining the highest throughput across all QPS levels. While vLLM-TP2 and SGLang-Chunked-TP2 exhibit rising TBT beyond 200 ms once QPS exceeds 13, DuetServe sustains stable per-token latency below 150 ms even under saturation. The SGLang-Default-TP2 baseline again suffers from unbounded TBT growth due to frequent prefill interruptions, whereas Dynamo-1P1D achieves the lowest TBT but at the expense of throughput. Its prefill GPU becomes the bottleneck, leaving the decode GPU underutilized because its throughput cannot keep pace with the decode stage. Overall, these results confirm that DuetServe’s adaptive spatial multiplexing scales effectively under multi-GPU execution, maintaining low decoding latency while avoiding the inefficiency and imbalance inherent in fully disaggregated PD configurations.

![Figure 7](duetserve-assets/figure-07.png)

**Figure 7.** The end-to-end performance of Azure-Code workload with Qwen3-14B (TP = 2).

Appendix A includes additional ablations to validate key design choices. We evaluate roofline predictor accuracy across TPC counts, compare DuetServe with static SM partitions, and study sensitivity to different prefill–decode lengths, showing larger gains for prefill-heavy workloads. Appendix B further discusses scaling to larger clusters, communication modeling, and system limitations.

## 6. Related Work

**LLM Serving Frameworks.** Early LLM serving systems focused on unified execution to improve throughput and memory efficiency. ORCA (Yu et al., 2022) introduced iteration-level scheduling (i.e., continuous batching), admitting and retiring requests at each step to reduce request latency and improve GPU utilization. FastServe (Wu et al., 2026) later challenged the standard first-come, first-served policy, proposing a skip-join multi-level feedback queue scheduler that preempts at token granularity to mitigate head-of-line blocking from long requests. vLLM (Kwon et al., 2023) addressed KV cache memory fragmentation via PagedAttention, by dividing memory space into blocks and allocating them to requests on demand. SGLang (Zheng et al., 2024) proposed RadixAttention to maximize KV reuse across multi-turn generations through a prefix-tree cache. Sarathi-Serve (Agrawal et al., 2024b) improved efficiency through chunked prefill, bounding per-iteration work with a token budget to reduce pipeline bubbles. DeepSpeed-FastGen (Holmes et al., 2024) adopts a similar Dynamic SplitFuse strategy that composes prefill and decode tokens into uniform-sized batches to sustain high throughput.

**GPU Resource Sharing.** GPU resource sharing focuses on efficient allocation among multiple ML workloads. GSLICE (Dhakal et al., 2020) and KRISP (Chow et al., 2023) apply spatial partitioning to colocate tasks, while Orion (Strati et al., 2024), REEF (Han et al., 2022), and BLESS (Zhang et al., 2025) leverage fine-grained temporal multiplexing for DNN inference. However, these target general ML workloads, not LLM-specific needs. MuxServe (Duan et al., 2024) addresses this gap by combining spatial and temporal sharing to colocate multiple LLMs, allocating separate GPU resources to prefill and decode. MuxWise (Chen et al., 2025) partitions SMs statically for concurrent execution of prefill and decode phases, whereas Bullet (Lin et al., 2026) and Semi-PD (Hong et al., 2025) dynamically adapt SM allocation using feedback loops and latency models. Nexus (Shi et al., 2025) further optimizes GPU spatial sharing with a runtime KV-aware analytical model. At the kernel level, NanoFlow (Zhu et al., 2025) overlaps compute, memory, and network operations, while POD-Attention (Kamath et al., 2025) fuses prefill and decode attention kernels into a single one to maximize SM utilization.

**PD Disaggregated Systems.** To reduce phase interference, recent systems decouple prefill and decode across heterogeneous hardware. DistServe (Zhong et al., 2024) assigns each phase to separate GPUs and searches for optimal model-parallel strategies per phase. Splitwise (Patel et al., 2024) explores both homogeneous and heterogeneous device configurations to optimize cost, throughput, and power efficiency. TetriInfer (Hu et al., 2024b) employs a two-level scheduling algorithm with resource prediction to balance load across GPUs. Mooncake (Qin et al., 2025) and MemServe (Hu et al., 2024a) introduce distributed KV cache memory pools to enable cache reuse, while Wind-Serve (Feng et al., 2025) reduces GPU underutilization through stream-based dynamic rescheduling across prefill and decode instances. Dynamo (NVIDIA, 2025c) further proposes KV-aware request routing and multi-level memory KV cache offloading.

However, these approaches add system complexity through cross-instance orchestration and KV cache transfer overhead, and adapt poorly to dynamic traffic: the prefill-to-decode ratio is fixed at coarse, whole-GPU granularity, so rebalancing it demands costly reconfiguration that is too slow to track request-level fluctuations (Appendix B). DuetServe instead attains disaggregation-level isolation within a single device at fine SM granularity, avoiding both inter-GPU KV transfers and runtime reconfiguration overhead.

## 7. Conclusion

We presented DuetServe, an adaptive framework that unifies the high utilization of aggregated serving with the isolation of disaggregation. Guided by an attention-aware roofline model, DuetServe dynamically partitions SMs to decouple prefill and decode on a single GPU, while its look-ahead dispatch engine minimizes synchronization overheads. Our evaluations confirm that DuetServe maximizes hardware efficiency, achieving up to 1.3× higher throughput than state-of-the-art baselines while maintaining low Time-Between-Tokens service level objectives.

## Impact Statement

This paper presents system research aimed at improving the efficiency and reliability of real-time LLM serving. While such advances can enable broader deployment and lower operational cost, we do not anticipate societal consequences that require specific emphasis beyond standard considerations for responsible use of LLM-based systems.

## Acknowledgment

We sincerely thank all the reviewers for their time and constructive comments. This material is based upon work supported by NSF award number 2224319, REAL@USC-Meta center, and VMware gift. We thank Yongqin Wang for his helpful discussions and feedback during this work.

## References

Agrawal, A., Kedia, N., Mohan, J., Panwar, A., Kwatra, N., Gulavani, B. S., Ramjee, R., and Tumanov, A. Vidur: A large-scale simulation framework for llm inference. In Gibbons, P., Pekhimenko, G., and Sa, C. D. (eds.), Proceedings of Machine Learning and Systems, volume 6, pp. 351–366, 2024a.

Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B., Tumanov, A., and Ramjee, R. Taming throughput-latency tradeoff in llm inference with sarathi-serve. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24), pp. 117–134, 2024b.

Bakita, J. and Anderson, J. H. Hardware compute partitioning on nvidia gpus. In 2023 IEEE 29th Real-Time and Embedded Technology and Applications Symposium (RTAS), pp. 54–66, 2023. doi: 10.1109/RTAS58335.2023.00012.

Chen, Y., Cui, W., Zhao, H., Xu, Z., Fan, X., Chen, X., Zhou, Y., Sun, S., He, B., and Chen, Q. Towards high-goodput llm serving with prefill-decode multiplexing. arXiv preprint arXiv:2504.14489, 2025.

Chow, M., Jahanshahi, A., and Wong, D. Krisp: Enabling kernel-wise right-sizing for spatial partitioned gpu inference servers. In Proceedings of the 29th IEEE International Symposium on High Performance Computer Architecture (HPCA), 2023.

Dhakal, A., Kulkarni, S. G., and Ramakrishnan, K. K. Gslice: controlled spatial sharing of gpus for a scalable inference platform. In Proceedings of the 11th ACM Symposium on Cloud Computing, SoCC ’20, pp. 492–506, New York, NY, USA, 2020. Association for Computing Machinery. ISBN 9781450381376. doi: 10.1145/3419111.3421284.

Duan, J., Lu, R., Duanmu, H., Li, X., Zhang, X., Lin, D., Stoica, I., and Zhang, H. Muxserve: Flexible spatial-temporal multiplexing for multiple llm serving. In Proceedings of the 41st International Conference on Machine Learning (ICML), volume 235 of Proceedings of Machine Learning Research, pp. 11905–11917, 2024.

Feng, J., Huang, Y., Zhang, R., Liang, S., Yan, M., and Wu, J. Windserve: Efficient phase-disaggregated llm serving with stream-based dynamic scheduling. In Proceedings of the 52nd Annual International Symposium on Computer Architecture, ISCA ’25, pp. 1283–1295, New York, NY, USA, 2025. Association for Computing Machinery. ISBN 9798400712616. doi: 10.1145/3695053.3730999.

Gemini-Team, Anil, R., Borgeaud, S., Alayrac, J.-B., Yu, J., Soricut, R., Schalkwyk, J., Dai, A. M., Hauth, A., Millican, K., Silver, D., and et al. Gemini: A family of highly capable multimodal models, 2024. URL <https://arxiv.org/abs/2312.11805>.

Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., Yang, A., Fan, A., Goyal, A., Hartshorn, A., Yang, A., Mitra, A., Sravankumar, A., Korenev, A., Hinsvark, A., Rao, A., Zhang, A., and et al. The llama 3 herd of models, 2024. URL <https://arxiv.org/abs/2407.21783>.

Han, M., Zhang, H., Chen, R., and Chen, H. Microsecond-scale preemption for concurrent gpu-accelerated dnn inferences. In 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22), pp. 539–558, 2022.

Holmes, C., Tanaka, M., Wyatt, M., Awan, A. A., Rasley, J., Rajbhandari, S., Aminabadi, R. Y., Qin, H., Bakhtiari, A., Kurilenko, L., and He, Y. Deepspeed-fastgen: High-throughput text generation for llms via mii and deepspeed-inference, 2024. URL <https://arxiv.org/abs/2401.08671>.

Hong, K., Chen, L., Wang, Z., Li, X., Mao, Q., Ma, J., Xiong, C., Wu, G., Han, B., Dai, G., et al. semi-pd: Towards efficient llm serving via phase-wise disaggregated computation and unified storage. arXiv preprint arXiv:2504.19867, 2025.

Hu, C., Huang, H., Hu, J., Xu, J., Chen, X., Xie, T., Wang, C., Wang, S., Bao, Y., Sun, N., and Shan, Y. Memserve: Context caching for disaggregated llm serving with elastic memory pool, 2024a. URL <https://arxiv.org/abs/2406.17565>.

Hu, C., Huang, H., Xu, L., Chen, X., Xu, J., Chen, S., Feng, H., Wang, C., Wang, S., Bao, Y., et al. Inference without interference: Disaggregate llm inference for mixed downstream workloads. arXiv preprint arXiv:2401.11181, 2024b.

Kamath, A. K., Prabhu, R., Mohan, J., Peter, S., Ramjee, R., and Panwar, A. Pod-attention: Unlocking full prefill-decode overlap for faster llm inference. In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2, pp. 897–912, 2025.

Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In Proceedings of the 29th symposium on operating systems principles, pp. 611–626, 2023.

Li, G., Hammoud, H. A. A. K., Itani, H., Khizbullin, D., and Ghanem, B. Camel: Communicative agents for ”mind” exploration of large language model society. In Thirty-seventh Conference on Neural Information Processing Systems, 2023.

Lin, Z., Xu, H., Chen, G., Chen, Z., Lu, Y., and Zhang, X. Bullet: Boosting gpu utilization for llm serving via dynamic spatial-temporal orchestration. In Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS ’26), Volume 2, pp. 290–306, 2026. doi: 10.1145/3779212.3790135.

Liu, Y., Zhang, K., Li, Y., Yan, Z., Gao, C., Chen, R., Yuan, Z., Huang, Y., Sun, H., Gao, J., He, L., and Sun, L. Sora: A review on background, technology, limitations, and opportunities of large vision models, 2024. URL <https://arxiv.org/abs/2402.17177>.

LMCache. Bringing state-of-the-art pd speed to vllm v1 with lmcache, April 29 2025. URL <https://blog.lmcache.ai/2025-04-29-pdbench/>. Accessed: 2025-10-29.

Luo, J., Zhang, W., Yuan, Y., Zhao, Y., Yang, J., Gu, Y., Wu, B., Chen, B., Qiao, Z., Long, Q., Tu, R., Luo, X., Ju, W., Xiao, Z., Wang, Y., Xiao, M., Liu, C., Yuan, J., Zhang, S., Jin, Y., Zhang, F., Wu, X., Zhao, H., Tao, D., Yu, P. S., and Zhang, M. Large language model agent: A survey on methodology, applications and challenges, 2025.

Microsoft. Azure llm inference trace 2023, 2023. URL <https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md>.

Mitra, T., Borkar, R., Bhatia, N., Raj, S., Zhou, H., Pei, Y. R., Venkatesan, V., Kranen, K., Matas, R., Mudigere, D., Zhao, R., Golub, M., Dutta, A., Nambi, S., Madduri, S., Jani, D., Pharris, B., Neeman, I., and Rouhani, B. D. Beyond the buzz: A pragmatic take on inference disaggregation. In Ninth Conference on Machine Learning and Systems, 2026. URL <https://openreview.net/forum?id=NqC5tcBsa0>.

NVIDIA. Nvidia dynamo high level architecture. <https://docs.nvidia.com/dynamo/latest/design_docs/architecture.html#disaggregated-serving>, 2025a. Accessed: 2025-10-29.

NVIDIA. Cuda runtime api: Graph management, 2025b. URL <https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html>. Accessed: 2025-10-29.

NVIDIA. Nvidia dynamo – a low-latency distributed inference framework, 2025c. URL <https://developer.nvidia.com/dynamo>. Accessed: 2025-10-29.

NVIDIA. Green contexts - cuda driver api, 2025d. URL <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html>. Accessed: 2025-10-29.

NVIDIA. Multi-instance gpu (mig), 2025e. URL <https://www.nvidia.com/en-us/technologies/multi-instance-gpu/>. Accessed: 2025-10-29.

NVIDIA. Multi-process service (mps), 2025f. URL <https://docs.nvidia.com/deploy/mps/index.html>. Accessed: 2025-10-29.

OpenAI, Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F. L., Almeida, D., Altenschmidt, J., Altman, S., Anadkat, S., Avila, R., Babuschkin, I., Balaji, S., Balcom, V., and et al. Gpt-4 technical report, 2024a. URL <https://arxiv.org/abs/2303.08774>.

OpenAI, Hurst, A., Lerer, A., Goucher, A. P., Perelman, A., Ramesh, A., Clark, A., Ostrow, A., Welihinda, A., Hayes, A., Radford, A., Madry, A., Baker-Whitcomb, A., Beutel, A., Borzunov, A., Carney, A., Chow, A., Kirillov, A., Nichol, A., Paino, A., Renzin, A., Passos, A. T., and et al. Gpt-4o system card, 2024b. URL <https://arxiv.org/abs/2410.21276>.

Patel, P., Choukse, E., Zhang, C., Shah, A., Goiri, Í., Maleki, S., and Bianchini, R. Splitwise: Efficient generative llm inference using phase splitting. In 2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA), pp. 118–132. IEEE, 2024.

PyTorch. Introduction to torch.compile, 2025. URL <https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>. Accessed: 2025-10-29.

Qin, R., Li, Z., He, W., Cui, J., Ren, F., Zhang, M., Wu, Y., Zheng, W., and Xu, X. Mooncake: Trading more storage for less computation—a kvcache-centric architecture for serving llm chatbot. In 23rd USENIX Conference on File and Storage Technologies (FAST 25), pp. 155–170, 2025.

Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., and Dao, T. Flashattention-3: Fast and accurate attention with asynchrony and low-precision. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024. URL <https://openreview.net/forum?id=tVConYid20>.

Shi, X., Cai, C., Du, J., and Jia, Z. Nexus: Proactive intra-gpu disaggregation of prefill and decode in llm serving. arXiv preprint arXiv:2507.06608, 2025.

Strati, F., Ma, X., and Klimovic, A. Orion: Interference-aware, fine-grained gpu sharing for ml applications. In Proceedings of the Nineteenth European Conference on Computer Systems, pp. 1075–1092, 2024.

vLLM. Cuda graphs compatibility of attention backends, 2025a. URL <https://docs.vllm.ai/en/latest/design/cuda_graphs.html>. Accessed: 2025-10-29.

vLLM. vllm: A high-throughput and memory-efficient library for llm inference and serving. <https://github.com/vllm-project/vllm>, 2025b. Accessed: 2025- 10-29.

Won, W., Heo, T., Rashidi, S., Sridharan, S., Srinivasan, S., and Krishna, T. Astra-sim2.0: Modeling hierarchical networks and disaggregated systems for large-model training at scale. In 2023 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS), pp. 283–294, 2023. doi: 10.1109/ISPASS57527.2023.00035.

Wu, B., Zhong, Y., Zhang, Z., Liu, S., Liu, F., Sun, Y., Huang, G., Liu, X., and Jin, X. Fastserve: Iteration-level preemptive scheduling for large language model inference. In 23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI 26), pp. 57– 74, 2026.

Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., Zheng, C., Liu, D., Zhou, F., Huang, F., Hu, F., Ge, H., Wei, H., Lin, H., Tang, J., Yang, J., Tu, J., and et al. Qwen3 technical report, 2025. URL <https://arxiv.org/abs/2505.09388>.

Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A distributed serving system for transformer-based generative models. In 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22), pp. 521–538, 2022.

Zhang, Q., Ng, K. K. W., Kazer, C., Yan, S., Sedoc, J., and Liu, V. Mimicnet: Fast performance estimates for data center networks with machine learning. In Proceedings of the ACM SIGCOMM 2021 Conference, 2021. doi: 10.1145/3452296.3472926.

Zhang, S., Chen, Q., Cui, W., Zhao, H., Xue, C., Zheng, Z., Lin, W., and Guo, M. Improving gpu sharing performance through adaptive bubbleless spatial-temporal sharing. In Proceedings of the Twentieth European Conference on Computer Systems, pp. 573–588, 2025.

Zheng, L., Yin, L., Xie, Z., Sun, C. L., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., et al. Sglang: Efficient execution of structured language model programs. Advances in neural information processing systems, 37:62557–62583, 2024.

Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., and Zhang, H. Distserve: Disaggregating prefill and decoding for goodput-optimized large language model serving. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24), pp. 193–210, 2024.

Zhu, K., Gao, Y., Zhao, Y., Zhao, L., Zuo, G., Gu, Y., Xie, D., Ye, Z., Kamahori, K., Lin, C.-Y., et al. Nanoflow: Towards optimal large language model serving throughput. In 19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25), pp. 749–765, 2025.

## A. Ablation Study

**Roofline Modeling Accuracy.** Figure 8 compares the profiled latency with the latency estimated by the roofline analytical model for both the 8 × 1024 prefill and 16 × 1024 decode workloads on Qwen3-8B (TP = 1) and Qwen3-14B (TP = 2). For the compute-bound prefill phase, the model tracks the measured latency closely across different TPC counts, showing nearly linear latency reduction until about 40 TPCs, after which the curve flattens as compute throughput saturates. This confirms that prefill latency is dominated by SM compute utilization rather than memory bandwidth.

For decode kernels, especially when the decode stream is assigned only a small number of TPCs, the model is intentionally conservative and tends to overestimate latency. This can introduce some compute bubbles on the decode side. However, this typically does not change the optimal partition by much: the objective is to maximize overall token throughput, and decode contributes relatively little to throughput because each decode request produces only one token per step and decode batches generate far fewer tokens than prefill batches.

In contrast, underestimating decode latency is more harmful. If decode takes longer than predicted, the optimizer may allocate too few resources to decode and over-provision prefill. This can force prefill to wait at synchronization points, creating bubbles on the prefill side and reducing overall token throughput. We can calibrate the roofline model to better match decode latency; however, in our experiments this calibration does not lead to a noticeable performance improvement.

![Figure 8](duetserve-assets/figure-08.png)

**Figure 8.** Profiled and roofline-modeled latency comparison.

**Static SM Partitioning.** Figure 9 compares system throughput under different static SM partitioning ratios for Qwen3-8B (TP = 1) and Qwen3-14B (TP = 2) across the Azure-Code, Azure-Conv, and Mooncake workloads. The three configurations Sd22-Sp44, Sd33-Sp33, and Sd44-Sp22 represent fixed SM allocations between the decode and prefill phases. Throughput varies noticeably across workloads, confirming that static partitioning leads to persistent imbalance: either idle compute resources in one phase or congestion in the other. In contrast, DuetServe’s adaptive scheduling dynamically reallocates SMs at runtime, maintaining balanced utilization and higher concurrency under diverse traffic conditions.

![Figure 9](duetserve-assets/figure-09.png)

**Figure 9.** Throughput comparison across workloads and models using static SM partitioning versus DuetServe.

**Workload Sensitivity.** We evaluate DuetServe on synthetic workloads by fixing the input sequence length (ISL) and varying the output sequence length (OSL). Table 2 compares DuetServe with vLLM across three workloads under maximum serving capacity. When the generation is short, DuetServe provides the largest benefit. As the workload becomes more decode-dominant, the TBT improvements become marginal. This trend is consistent with observations in recent PD disaggregation studies (Mitra et al., 2026; NVIDIA, 2025a): isolating prefill from decode is most beneficial when prefill contributes a large fraction of iteration latency, while decode-heavy regimes inherently exhibit less prefill–decode contention and thus approach the behavior of PD aggregation.

DuetServe operates in PD aggregated mode by default and activates PD-style isolation via SM partitioning only when the roofline predictor flags a potential TBT violation. Consequently, in decode-heavy regimes where interference is limited, DuetServe largely remains in aggregated execution and avoids the persistent costs of conventional PD disaggregation, such as duplicating model weights and transferring KV caches between prefill and decode resources.

**Table 2.** Performance comparison between DuetServe and vLLM under synthetic workloads.

| ISL | OSL | ISL/OSL | Throughput (req/s), vLLM → DuetServe | Mean TBT (ms), vLLM → DuetServe | Throughput gain (DuetServe / vLLM) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 64 | 64 | 10.0 → 12.8 | 170 → 105 | 1.28× |
| 4096 | 1024 | 4 | 8.8 → 9.8 | 55 → 50 | 1.11× |
| 4096 | 2048 | 2 | 6.9 → 7.2 | 45 → 44 | 1.04× |

**Latency Breakdown.** Figure 10 shows CPU and GPU activities and SM utilization over two consecutive iterations during LLM serving. In the first iteration, the scheduler assigns 48 TPCs to the prefill stream and 18 TPCs to the decode stream, running five decode steps before synchronizing with prefill execution. The CPU scheduling overhead, including solving the optimal GPU partitioning configuration, remains below 1 ms. Decode kernels are launched first, causing a short delay before prefill execution begins, but both streams sustain high overlap and stable SM efficiency. In the second iteration, the execution switches back to PD aggregated mode on the main stream, where prefill and decode requests execute synchronously in a unified context. This transition highlights DuetServe’s adaptive scheduler, which alternates between spatial and temporal sharing based on workload characteristics and predicted latency.

![Figure 10](duetserve-assets/figure-10.png)

**Figure 10.** Profiled CPU and GPU activities showing DuetServe’s concurrent prefill and decode execution.

## B. Discussion and Limitations

**Cluster Size and PD-Ratio Flexibility.** With a larger GPU pool, device-level PD disaggregation gains a richer partition space (e.g., 2P+6D on eight GPUs) that can better match a workload. DuetServe is orthogonal: it partitions at SM granularity (66 TPC groups on H100), enabling finer allocation that remains useful in large deployments. To illustrate this, Table 3 compares DuetServe (TP = 8) against Dynamo on eight H100 GPUs for Qwen3-32B on Azure-Conv at QPS = 24. Dynamo starts at 4P+4D and lets its planner reconfigure to the best ratio at runtime, but its throughput suffers from the cost of PD reconfiguration: switching a GPU’s role preempts in-flight decode requests, and the new prefill GPU must reload and warm up the model and rebuild its KV cache, taking roughly 40 s, during which the system runs at reduced capacity. DuetServe resolves allocation at each scheduling iteration with negligible reconfiguration latency and no in-flight request loss, achieving 1.4× higher throughput, lower TTFT, and 93.5% average GPU utilization; Dynamo’s lower TBT reflects underutilized decode workers, consistent with its 74.6% utilization. Due to resource limits, this experiment is confined to a single 8-GPU node. More broadly, device-level disaggregation faces challenges DuetServe avoids: (i) the optimal PD ratio depends on the output-length distribution, which is generally unknown at serving time, so a mismatched ratio underutilizes resources until reconfiguration; (ii) switching a GPU’s role requires reallocating KV-cache memory and reloading the model, far too slow for request-level fluctuations; and (iii) duplicated weights and cross-GPU KV-cache transfers raise memory and bandwidth pressure. Characterizing how DuetServe’s advantage scales with cluster size and PD-ratio flexibility is future work.

**Table 3.** Eight-GPU comparison on Azure-Conv (Qwen3-32B, QPS = 24). Dynamo starts at 4P+4D and lets its planner reconfigure (e.g., to 6P+2D or 2P+6D); DuetServe runs TP = 8.

| System | Throughput (req/s) | TTFT (s) | TBT (ms) | Avg GPU util. |
| --- | ---: | ---: | ---: | ---: |
| Dynamo | 5.69 | 110.2 | 23.1 | 74.6% |
| DuetServe | 8.02 | 58.9 | 104.7 | 93.5% |

**Communication Modeling.** Our roofline model captures intra-node NVLink communication for tensor parallelism (Section 4.1). Extending it to multi-node clusters with diverse network topologies would require richer communication models; analytical and learned frameworks such as ASTRA-sim (Won et al., 2023) and MimicNet (Zhang et al., 2021) are promising components to integrate for large-scale prediction.

**Failure Handling and Heterogeneity.** The roofline model predicts prefill latency accurately and is intentionally conservative for decode under small TPC allocations (Appendix A). In our evaluation, SLO misses were rare and confined to extreme saturation, where the arrival rate exceeds peak capacity and no scheduling policy can fully prevent violations. Heterogeneous deployments (e.g., compute-optimized GPUs for prefill, memory-optimized GPUs for decode) are a further direction, though current datacenters typically co-locate high compute and high memory capacity on the same server-grade GPUs and favor homogeneous clusters for operational simplicity.
