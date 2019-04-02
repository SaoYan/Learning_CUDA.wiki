- [GPU hardware architecture overview](#gpu-hardware-architecture-overview)
- [Profile-driven optimization](#profile-driven-optimization)
  - [Overview](#overview)
  - [Profile tools](#profile-tools)

<h1>CUDA execution model</h1>   

## GPU hardware architecture overview   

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

## Profile-driven optimization  

### Overview

[Official document for CUDA profile](https://docs.nvidia.com/cuda/profiler-users-guide/index.html)  

* Developing an HPC application usually involves two major steps: developing the code for correctness; improving the code for performance. It is natural to use a profile-driven approach for the second step.  

* Profiling is the act of analyzing program performance by measuring:  
  * The space (memory) or time complexity of application code  
  * The use of particular instructions  
  * The frequency and duration of function calls  

* Terms  
![](asset/ch3_5.png)  

To identify the performance bottleneck of a kernel, it is important to **choose appropriate performance metrics** and **compare measured performance to theoretical peak performance**.   

### Profile tools  
(More details to be added for this section...)

1. nvvp - a standalone visual profiler  

* displaying a timeline of program activity on both the CPU and GPU, helping you to identify opportunities for performance improvement  
* analyzing your application for potential performance bottlenecks and suggests actions to take to eliminate or reduce those bottlenecks  

2. nvprof - a command line profiler  

* collecting a timeline of CUDA-related activities on both the CPU and GPU, including kernel exe- cution, memory transfers, and CUDA API calls
* collecting hardware counters and performance metrics for CUDA kernels  

3. NVIDIA Nsight Compute & NVIDIA Nsight Systems  

Visual Profiler and nvprof will be deprecated in a future CUDA release. It is recommended to use next-generation tools [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute) for GPU profiling and [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems) for GPU and CPU sampling and tracing.  