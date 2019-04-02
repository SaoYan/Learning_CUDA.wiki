- [GPU hardware architecture overview](#gpu-hardware-architecture-overview)

<h1>CUDA execution model</h1>   

## GPU hardware architecture overview

From logic view to hardware view:  
![](asset/ch3_1.png)  

* Streaming Multiprocessor (SM): architectural building block of GPU
  * One GPU can have multiple SMs.  
  * When a kernel grid is launched, the thread blocks of that kernel grid are distributed among available SMs for execution.  
  * **A thread block is scheduled on only one SM**; an SM can hold more than one thread block at the same time.  
  * Shared memory (L1 cache) and registers are resources in each SM. **Shared memory is partitioned among thread blocks** resident on the SM and **registers are partitioned among threads**.  
* Single Instruction Multiple Thread (SIMT)  
  * **Threads are executed in groups of 32 called warps**. All threads in a warp execute the same instruction at the same time.  
  * Optimizing your workloads to fit within the boundaries of a warp (group of 32 threads) will generally lead to more efficient utilization of GPU compute resources.  
* SIMT vs. SIMD (Single Instruction, Multiple Data)  
  * Same: broadcasting the same instruction to multiple execution units.  
  * Different: SIMD requires that all vector elements in a vector execute together in a unified synchronous group, whereas SIMT allows multiple threads in the same warp to execute independently.  