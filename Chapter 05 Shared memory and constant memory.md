- [1. Introduction to shared memory](#1-introduction-to-shared-memory)
  - [1.1 Shared memory allocation](#11-shared-memory-allocation)
  - [1.2 Shared memory banks](#12-shared-memory-banks)
    - [Bankc conflict](#bankc-conflict)
  - [1.3 Shared memory access mode](#13-shared-memory-access-mode)

https://devblogs.nvidia.com/efficient-matrix-transpose-cuda-cc/

## 1. Introduction to shared memory

* A fixed amount of shared memory is allocated to each thread block when it starts executing. This shared memory address space is shared by all threads in a thread block. Its contents have the same lifetime as the thread block in which it was created.   
* Shared memory accesses are issued per warp. Ideally, each request to access shared memory by a warp is serviced in one transaction. In the worst case, each request to shared memory is executed sequentially in 32 unique transactions.  
* If multiple threads access the same word in shared memory, one thread fetches the word, and sends it to the other threads via multicast.  
* Shared memory is partitioned among all resident thread blocks on an SM. Therefore, shared memory is a critical resource that limits device parallelism.  

### 1.1 Shared memory allocation  

You can allocate shared memory variables either **statically** or **dynamically**. 

Shared memory can also be declared as either **local to a CUDA kernel** or **globally in a CUDA source code file**. If declared inside a kernel function, the scope of the variable is local to the kernel. If declared outside of any kernels in a file, the scope of this variable is global to all kernels.  

* allocating statically

```
__shared__ float var[size_y][size_x];
```

* allocating dynamically

If the size of shared memory is unknown at compile time, you can declare an un-sized array with the *extern* keyword.  

```
extern __shared__ float var[];
```

You need to dynamically allocate shared memory at each kernel invocation by specifying the desired size in bytes as a third argument.  

```
kernel_name<<<grid, block, n * sizeof(float)>>>(...)
```

**Note: you can only declare 1D arrays dynamically.**  

### 1.2 Shared memory banks  

* What is banks?  
To achieve high memory bandwidth, shared memory is divided into 32 equally-sized memory modules, called **banks**, which can be accessed simultaneously. There are 32 banks because there are 32 threads in a warp.  

* How does this influence the performance?  
Depending on the compute capability of a GPU, the addresses of shared memory are mapped to different banks in different patterns (more on this later). **If a shared memory load or store operation issued by a warp does not access more than one memory location per bank, the operation can be serviced by one memory transaction.** Otherwise, the operation is serviced by multiple memory transactions, thereby decreasing memory bandwidth utilization.  

#### Bankc conflict  

When multiple addresses in a shared memory request fall into the same memory bank, a bank conflict occurs, causing the request to be replayed.  

Three typical situations occur when a request to shared memory is issued by a warp: 
* Parallel access: multiple addresses accessed across multiple banks (Optimally, a conflict-free shared memory access is performed when every address is in a separate bank.)   
* Serial access: (the worst pattern) multiple addresses accessed within the same bank   
* Broadcast access: a single address read in a single bank (One memory transaction is executed, and the accessed word is broadcast to all requesting threads. The bandwidth utilization is poor because only a small number of bytes are read.)  

**Note**: A bank conflict does not occur when two threads from the same warp **access the same address**.
* Read: the word is broadcast to the requesting threads  
* write: the word is written by only one of the threads (which thread performs the write is undefined)  

### 1.3 Shared memory access mode  

**Shared memory bank width** defines which shared memory addresses are in which shared memory banks. Memory bank width varies for devices, and two typical casees are 4-byte and 8-byte band width. Successive 32-bit words map to successive banks. The calculation of bank index follows: *bank index = (byte address / bank width) % 32*  

For example, for 4-byte band width:  
![](ch4_37.png)  