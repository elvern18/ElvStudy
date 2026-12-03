# TPU

[https://jax-ml.github.io/scaling-book/tpus/](https://jax-ml.github.io/scaling-book/tpus/)

![image.png](images/image.png)

TPU is a compute core (TensorCore) that specalise in matrix multiplication speed attached to a stack of fast memory — high-bandiwdth memory (HBM) 

TPU v5p is one of the most powerful modern day TPUs,, that can do `2.5e14` bf16 FLOPs/s/core. A single pod of 8960 chips can do 4 bf16 exaFLOPs/s. 

# TPU Components:

## Matrix Multiply Unit (MXU)

MXU performs 1 `bf16[8,128] @ bf16[128,128] -> f32[8,128]` matrix multiply every 8 cycles using systolic array 

- This is about `5e13`  bf16 FLOPs/s per MXU at 1.5GHz on TPU v5e. Most TensoreCores have 2 or 4MXUs, so the total bf16 FLOPs/s is `2e14`
- TPUs also support lower preicision matmuls with higher throughput (e.g. each TPU v5e chip can do `4e14` int8 OPs/s)

## Vector Processing Unit (VPU)

Performs general mathematical operations like ReLU activations, pointwise addition / multiplication between vectors and reductions (sum). 

## Vector Memory (VMEM)

Memory that is close to compute units — much smaller than HBM but with a much higher bandwidth to MXU. VMEM operators similar to a L1/L2 cache on CPUs, but is much larger and programmer-controlled. Data in HBM needs to copied into VMEM before TensoCore can do computation on it 

## High Bandwidth Memory (HBM)

Big chunk of fast memory that stores tensors for use by TensoreCore. HBM usually has capacity on the order of tens of GB. (e.g. TPU v6e has 16GB of HBM) 

During computation, tensors are streamed out of HBM through VMEM into MXU and teh results are written from VMEM back to HBM 

Bandwidth between HBM and TensoreCore (through VMEM) is known as HBM bandwidt (usually around 1-2TB/s) and limits how fast computation can be done in memory-bound workloads. 

For TPU v5e: 

peak bf16 FLOPs = 1.97 * 10^14 

HBM bandwidth = 8.2 * 10^11 bytes/s  

HBM Roofline (arithmetic intensity) = peak compute / bandwidth = peak bf16 FLOPs / HBM bandwidth = 240 FLOPs/byte

## Step-by-Step

Generally, all TPU operations are pipelined and overlapped. To perform a matmul `X @ A -> Y` :

1. TPU would first need to copy chunks of matrices A and X from HBM into VMEM,
2. Load them into MXU which multiples chunks of 8x128 and 128x128 for X and A respectively
3. Copy the result chunk by chunk back to HBM. 

To do this efficiently, matmul is pipelined so the copies to/from VMEM are overlapped with the MXU work. This allows the MXU to continue working instead of waiting on memory transfer keeping matmuls compute-bound, not memory-bound 

Hence, HBM ↔ VMEM and VMEM ↔ MXU bandiwdths set the limit on what computations TPUs can do. 

[https://jax-ml.github.io/scaling-book/assets/img/pointwise-product.gif](https://jax-ml.github.io/scaling-book/assets/img/pointwise-product.gif)

(GIF slightly inaccurate, should actually be streamed into MXU instead of the Vector unit) 

## VMEM and Arithmetic intensity (AI)

VMEM is much smaller than HBM but has a much higher bandwidth than HBM. 

VMEM bandwidth is around 22x higher than HBM bandiwdth, which means a MXU operation reading from/writing to VMEM requires only arithmetic intensity of ~ 10x to achieve peak FLOPs utilisation. 

- HBM Roofline threshold = 240 FLOPs/byte
- Since HBM Roofline = peak FLOPs per second / memory bandwidth bytes per second and VMEM bandwidth 22x of HBM, VMEM Roofline = 240/22 = 10.9x

Note that artithmetic intensity == roofline 

HBM lower bandwidth ⇒ MXU needs high arithmetic intensity to stay compute bound.

VMEM higher bandwidth ⇒ can support low arithmetic intensity algorithms while still staying compute bound, especially if everything can fit into VMEM. 

## Architecture

Chips are arranged in sets of 4 on a “tray” connected to a CPU host via PCIe network. 

Each chip has only 1 core. 

CPU ↔ HBM PCIe bandwidth is 16GB for TPUv4, which is 100x slower than HBM. We can load/offload data into the host (CPU) RAM, but not very quickly. 

![image.png](images/image%201.png)

# TPU Networking

Chips are connected to each other through inter-chip interconnects (ICI) network in a Pod. 

For older generation chips, ICI connects 4 nearest neighbours (with edge links). For new generation chips, ICI connects 6 neighbours. Note that they are direct links between chips that don’t go through hosts. 

![image.png](images/image%202.png)

Figure above shows new-generation chips ICI. 

Note that the 6 neighbours reduce max distance between any 2 nodes from N to N/2, making communication much faster. 

### TPU Topologies

1. Superpod

TPU pods connected by ICI can be really big. The max pod size (superpod) is `16x16x16` for TPU v4. Large pods are composed of reconfigurable cubes of 4x4x4 chips connected by optical wraparound links that we can reconfigure to connect very large topologies 

![image.png](images/image%203.png)

1. Small topologies `2x2x2` 

Can be requested, but doesn’t have wrap arounds ⇒ doubles the time of communication 

![image.png](images/image%204.png)

1. `16x16` with wraparounds along any axis of size 16

TPUs v5e and v6e cannot expand beyond a 16x16 torus but pods can still communicate with each other over standard data-center networking (DCN) which connects TPU hosts to each other. Again, smaller topologies can be requested without wraps on dims < 16 ⇒ doubles the time of  communication 

## Difference between TPU and GPU connectivity

![image.png](images/image%205.png)

The nearest-neighbour connectivity is a key difference between TPUs and GPUs.

- GPUs are connected with hierarchy of switches that approximate a point-to-point connection between every GPU, rather than using local connections like a TPU.
- GPUs within a node are directly connected, while larger topologies require $O(log(N))$ hops between each GPU.
    - GPUs can send arbitrary data within a small number of hops, but TPUs are much cheaper (since NVLink switches are expensive), simpler to wire, and can scale to much larger topologies because the number of links per device and bandwidth per device is constant.
    - Note: NVLink is the GPU-to-GPU interconnect link protocol
        - `GPU ── NVLink ── GPU` in small systems
        - `GPU ── NVLink ── NVSwitch / NVLink Switch ── NVLink ── GPU` in large systems
        - Used mostly within one GPU server/node

ICI is very fast relative to standard data-center networking, but is still slower than HBM bandwidth ⇒ means that when we split models across multiple chips, need to be careful to avoid bottlenecking MXU with slower cross-device communication.  

# Appendix

## TPU specs

| Model | Pod size | Host size | HBM capacity/chip | HBM BW/chip (bytes/s) | FLOPs/s/chip (bf16) | FLOPs/s/chip (int8) |
| --- | --- | --- | --- | --- | --- | --- |
| TPU v3 | 32x32 | 4x2 | 32GB | 9.0e11 | 1.4e14 | 1.4e14 |
| TPU v4p | 16x16x16 | 2x2x1 | 32GB | 1.2e12 | 2.75e14 | 2.75e14 |
| TPU v5p | 16x20x28 | 2x2x1 | 96GB | 2.8e12 | 4.59e14 | 9.18e14 |
| TPU v5e | 16x16 | 4x2 | 16GB | 8.2e11 | 1.97e14 | 3.94e14 |
| TPU v6e | 16x16 | 4x2 | 32GB | 1.6e12 | 9.20e14 | 1.84e15 |
| TPU7x | 4x4x576 | 2x2x1 | 192GB | 7.4e12 | 2.30e15 | 4.61e15 |

Host size refers to the topology of TPUs connected to a single host (e.g. TPU v5e has a single CPU host connected to 8 TPUs in a 4x2 topology). 
See the [TPU7x documentation](https://docs.cloud.google.com/tpu/docs/tpu7x) for more details on the latest generation. Here are interconnect figures:

| Model | ICI BW/link (one-way, bytes/s) | ICI BW/link (bidi, bytes/s) |
| --- | --- | --- |
| **TPU v3** | 1.0e11 | 2.0e11 |
| **TPU v4p** | 4.5e10 | 9.0e10 |
| **TPU v5p** | 9.0e10 | 1.8e11 |
| **TPU v5e** | 4.5e10 | 9.0e10 |
| **TPU v6e** | 9.0e10 | 1.8e11 |
| **TPU7x** | 9.0e10 | 1.8e11 |

We include both one-way (unidirectional) bandwidth and bidi (bidirectional) bandwidth since unidirectional bandwidth is more true to the hardware but bidirectional bandwidth occurs more often in equations involving a full ring.

PCIe bandwidth is typically around `1.6e10` bytes / second per TPU (`3.2e10` for TPU v6e), while DCN bandwidth is typically around `6.25e9` bytes / second per TPU (`12.5e9` for TPU v6e and TPU7x, and `3.125e9` for TPU v5e).