- [1. CUDA memory model](#1-cuda-memory-model)
  - [1.1 Memory hierarchy](#11-memory-hierarchy)
  - [1.2 CUDA memory model](#12-cuda-memory-model)
    - [Registers](#registers)
    - [](#)

<h1>Global memory</h1>   

## 1. CUDA memory model  

### 1.1 Memory hierarchy  

1. principle of locality  

* Temporal locality: this assumes that if a data location is referenced, then it is **more likely to be referenced again within a short time period** and less likely to be referenced as more and more time passes.   
* Spatial locality: this assumes that if a memory location is referenced, **nearby locations are likely to be referenced as well**.  


2. memory hierarchy  

* A memory hierarchy consists of multiple levels of memory with different latencies, band- widths, and capacities. In general, as processor-to-memory **latency increases**, the **capacity of that memory increases**.   
* This memory hierarchy is only useful because of the principle of locality.   
* A typical hierarchy 
![](asset/ch4_1.png)  
* The types of storage at the bottom of figure are generally characterized by:  
  * Lower cost per bit  
  * Higher capacity  
  * Higher latency  
  * Less frequently accessed by the processor  
* Main memory for both CPUs and GPUs is implemented using **DRAM** (Dynamic Random Access Memory) while lower-latency memory (such as CPU L1 cache) is implemented using **SRAM** (Static Random Access Memory). The largest and slowest level in the memory hierarchy is generally implemented using a **magnetic disk** or **flash drive**.  

### 1.2 CUDA memory model  

CUDA memory model exposes many types of programmable memory to you: registers, shared memory, local memory, constant memory, texture memory, global memory  

![](asset/ch4_2.png)  

* Shared memory: owned by a block; shared by all threads within the block  
* Local memory: owned by a thread  
* Global memory: accessible to all threads  
* Constant and texture memory: accessible to all threads; **read-only**  

(need a table: what is stored; lifespan; )

#### Registers  

* Registers are the fastest memory space on a GPU  
* What is stored in registers?  
  * An automatic variable declared in a kernel without any other type qualifiers is generally stored in a register.   
  * Arrays declared in a kernel may also be stored in registers, but only if the indices used to reference the array are constant and can be deter- mined at compile time.  
* Lifespan: the same as the corresponding kernel  
* How to influence the performance?  
  * fewer registers in your kernels --> may allow more thread blocks to reside on an SM --> increase occupancy  
  * If a kernel uses more registers than the hardware limit, the excess registers will spill over to local memory, which can have adverse performance consequences.  
* How to control the resources?  
  * providing additional information for each kernel to the compiler in the form of launch bounds  
  ```
    __global__ void
    __launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor) kernel(...) {
        // your kernel body 
    }
  ```
  * specifying maximum number of registers used by all kernels in a compilation unit using the *maxrregcount* compiler option; e.g.
  ```
  nvcc xxxx.cu -o xxxx -maxrregcount=32
  ```
  Note that the restriction set by *maxrregcount* is ignored for any kernels that have launch bounds specified.  


#### 