- [1. GPU hardware architecture overview](#1-gpu-hardware-architecture-overview)
- [2. Profile-driven optimization](#2-profile-driven-optimization)
  - [2.1 Overview](#21-overview)
  - [2.2 Profile tools](#22-profile-tools)
- [3. Understanding wrap execution](#3-understanding-wrap-execution)
  - [3.1 Overview](#31-overview)
  - [3.2 Wrap divergence](#32-wrap-divergence)
  - [3.3 Resource partitioning](#33-resource-partitioning)

<h1>CUDA execution model</h1>   

## 1. GPU hardware architecture overview   

1. GPU performance attributes  

There are two important features that describe GPU capability:
* Number of CUDA cores  
* Memory size  

There are two different metrics for describing GPU performance:  
* Peak computational performance: measuring computational capability; defined as how many single-precision or double-precision floating point calculations can be processed per second; usually expressed in **gflops (billion floating-point operations per second)** or **tflops (trillion floating-point calculations per second)**.  
* Memory bandwidth: the ratio at which data can be read from or stored to memory; usually expressed in **GB/s (gigabytes per second)**.

2. From logic view to hardware view:  
![](asset/ch3_1.png)  

* Streaming Multiprocessor (SM): architectural building block of GPU
  * One GPU can have multiple SMs.  
  * When a kernel grid is launched, the thread blocks of that kernel grid are distributed among available SMs for execution.  
  * **A thread block is scheduled on only one SM**; an SM can hold more than one thread block at the same time.  
  * Shared memory and registers are resources in each SM. **Shared memory is partitioned among thread blocks** resident on the SM and **registers are partitioned among threads**.  
  * While all threads in a thread block run logically in parallel, not all threads can execute physically at the same time (because the number of active wraps is limited by SM resources).  
* Single Instruction Multiple Thread (SIMT)  
  * **Threads are executed in groups of 32 called warps**. All threads in a warp execute the same instruction at the same time.  
  * Optimizing your workloads to fit within the boundaries of a warp (group of 32 threads) will generally lead to more efficient utilization of GPU compute resources.  
* SIMT vs. SIMD (Single Instruction, Multiple Data)  
  * Same: broadcasting the same instruction to multiple execution units.  
  * Different: SIMD requires that all vector elements in a vector execute together in a unified synchronous group, whereas SIMT allows multiple threads in the same warp to execute independently.  

3. Concurrent kernel execution: multiple kernels launched from the same application context executing on the same GPU as the same time; allows programs that execute a number of small kernels to fully utilize the GPU.  
![](asset/ch3_2.png)  

4. Dynamic Parallelism  
On GPUs that support this feature, **any kernel can launch another kernel** and manage any inter-kernel dependencies needed to correctly perform additional work. This feature makes it easier to create and optimize **recursive and data-dependent execution patterns**.  
![](asset/ch3_3.png)  

5. Hyper-Q
Hyper-Q adds more simultaneous hardware connections between the CPU and GPU, enabling CPU cores to simultaneously run more tasks on the GPU.  
![](asset/ch3_4.png)  

## 2. Profile-driven optimization  

### 2.1 Overview

[Official document for CUDA profile](https://docs.nvidia.com/cuda/profiler-users-guide/index.html)  

* Developing an HPC application usually involves two major steps: developing the code for correctness; improving the code for performance. It is natural to use a profile-driven approach for the second step.  

* Profiling is the act of analyzing program performance by measuring:  
  * The space (memory) or time complexity of application code  
  * The use of particular instructions  
  * The frequency and duration of function calls  

* Terms  
![](asset/ch3_5.png)  

To identify the performance bottleneck of a kernel, it is important to **choose appropriate performance metrics** and **compare measured performance to theoretical peak performance**.   

### 2.2 Profile tools  
(More details to be added for this section...)

1. nvvp - a standalone visual profiler  

* displaying a timeline of program activity on both the CPU and GPU, helping you to identify opportunities for performance improvement  
* analyzing your application for potential performance bottlenecks and suggests actions to take to eliminate or reduce those bottlenecks  

2. nvprof - a command line profiler  

* collecting a timeline of CUDA-related activities on both the CPU and GPU, including kernel exe- cution, memory transfers, and CUDA API calls
* collecting hardware counters and performance metrics for CUDA kernels  

3. NVIDIA Nsight Compute & NVIDIA Nsight Systems  

Visual Profiler and nvprof will be deprecated in a future CUDA release. It is recommended to use next-generation tools [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute) for GPU profiling and [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems) for GPU and CPU sampling and tracing.  

## 3. Understanding wrap execution  

### 3.1 Overview

Warps are the basic unit of execution in an SM. When you launch a grid of thread blocks, the thread blocks in the grid are distributed among SMs. Once a thread block is scheduled to an SM, threads in the thread block are further partitioned into warps. A warp consists of 32 consecutive threads and all threads in a warp are executed in Single Instruction Multiple Thread (SIMT) fashion; that is, all threads execute the same instruction, and each thread carries out that operation on its own private data.  
![](asset/ch3_6.png)  

Thread blocks can be configured to be one-, two-, or three-dimensional. However, **from the hardware perspective, all threads are arranged one-dimensionally**. Each thread has a unique ID in a block. ([computing global thread index](https://github.com/SaoYan/Learning_CUDA/blob/master/assets/CUDA-Thread-Indexing-Cheatsheet.pdf))  

A wrap is never splited between different thread blocks. If thread block size is not an even multiple of warp size, some threads in the last warp are left inactive, but **they still consume SM resources**, such as registers.   
For example: a two-dimensional thread block with 40 threads in the x dimension and 2 threads in the y dimension  
![](asset/ch3_7.png)  

### 3.2 Wrap divergence  

1. Introduction  
Consider the following statement within a kernel:   

```
if (cond) {
    ...
}
else {
    ...
}
```

Suppose for 16 threads in a warp executing this code, cond is true, but for the other 16 cond is false. Then half of the warp will need to execute the instructions in the if block, and the other half will need to execute the instructions in the else block. This is called "warp divergence"

**Warp divergence**: threads in **the same warp** executing **different instructions**.  
* Warp divergence can cause significantly degraded performance!  
* Different conditional values in **different warps** do not cause warp divergence.  

Q: What if we must need conditional statement within a kernel?  
A: Since warp assignment of threads in a thread block is deterministic, it may be possible (though not trivial, depending on the algorithm) to partition data in such a way as to ensure all threads in the same warp take the same control path in an application.  

2. Case study  

Case 1: The following code is a poor partitioning of data with an even and odd threads approach, causing warp divergence.   

```
__global__ void myKernel(float *c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.0f, b = 0.0f;
    if (idx % 2 == 0) a = 100.0f;
    else              b = 200.0f;
    c[idx] = a + b;
}
```

Case 2: interleaving data using a warp approach (instead of a thread approach). The condition *(tid/warpSize)%2==0* forces the branch granularity to be a multiple of warp size; the even warps take the if clause, and the odd warps take the else clause.  

```
__global__ void myKernel(float *c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.0f, b = 0.0f;
    if ((idx / wrapSize) % 2 == 0) a = 100.0f;
    else                           b = 200.0f;
    c[idx] = a + b;
}
```

3. Overserve wrap divergence using profile  

We can observe warp divergence by using the *nvprof* profiler to collect metrics from the GPU   
**Branch Efficiency**: the ratio of NON-divergent branches to total branches   

```
nvprof --metrics branch_efficiency ./simpleDivergence
```

We can also obtain the event counters for branch and divergent branch:

```
nvprof --events branch,divergent_branch ./simpleDivergence
```

4. nvcc compiler can automatically optimize branch divergence for short conditional code segments ("short" means the number of instructions in the body of conditional statement is less than a certain threshold).  

We can force nvcc to not optimize the kernel:   
```
nvcc -g -G simpleDivergence.cu -o simpleDivergence
```

### 3.3 Resource partitioning