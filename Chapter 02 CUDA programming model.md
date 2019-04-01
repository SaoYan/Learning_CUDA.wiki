- [GPU memory and threads](#gpu-memory-and-threads)
  - [API for GPU memory op](#api-for-gpu-memory-op)
  - [GPU thread hierarchy abstraction and memory structure](#gpu-thread-hierarchy-abstraction-and-memory-structure)
- [CUDA kernel funcions](#cuda-kernel-funcions)
  - [Writing CUDA kernel](#writing-cuda-kernel)
  - [Lauching CUDA kernel](#lauching-cuda-kernel)
  - [Debugging tricks](#debugging-tricks)
  - [Timing the kernal](#timing-the-kernal)

<h1>CUDA programming model</h1>   

## GPU memory and threads

### API for GPU memory op  

![](asset/ch2_1.png)  

### GPU thread hierarchy abstraction and memory structure   

* Thread abstration: grid of blocks & block of threads  
  * Grid: contains all threads spawned by *a single kernal launch*.  
  * Block: contains a group if threads that can cooperate with each other. (threads in different blocks cannot communicate) 
![](asset/ch2_2.png)  

* Memory structure  
  * Shared memory: each block has its *shared memory*; can be accessed by threads within kernel  
  * Global memory: all threads in a grid share the same *global memory*.  
![](asset/ch2_3.png)  

* access block/thread within kernel  
  * Dimension of grid and block: two built-in variables **gridDim** and **blockDim** (data type **dim3**)
  * ID of block and thread: two built-in variables **blockIdx** and **threadIdx** (data type **uint3**)
  * [How to compute the global thread index whintin kernel?](https://github.com/SaoYan/Learning_CUDA/blob/master/assets/CUDA-Thread-Indexing-Cheatsheet.pdf)  

## CUDA kernel funcions

### Writing CUDA kernel

* function types in CUDA
  * The **__device__** and **__host__** qualifierscanbeusedtogether,inwhichcasethefunctionis compiled for both the host and the device.  
  * **__global__** functions can also be called from devices of compute capability 3.
  * Kernel is **__global__**  
  
![](asset/ch2_4.png)  

* CUDA kernal must
  * access device memory only  
  * has void return type
  * no support a variable number of argument
  * no support function pointers
  * be asynchronous  

Example: adding two vector together  

C function:
```
void sumArraysOnHost(float *A, float *B, float *C, const int N) {
    for (int i = 0; i < N; i++) {
        C[i] = A[i] + B[i];
    }
}
```

CUDA kernel (suppose grid(1), block(N)): 
```
__global__ void sumArraysOnDevice(float *A, float *B, float *C) {
    int i = threadIdx.x;
    C[i] = A[i] + B[i];
}
```

Lauching this kernel:
```
sumArraysOnDevice<<<1, N>>>(A, B, C);
```

### Lauching CUDA kernel

```
kernel_name<<<grid, block>>>(args...)
```

* A kernal call is asynchronous w.r.t the host thread; but we can but we can force the host to wait for the kernel to complete by calling **cudaDeviceSynchronize()**  
* Some CUDA run-time APIs are implicitly synchronized. For example **cudaMemcpy()**: data copy starts after all previous kernel calls are completed; the host must wait for the copy to complete

### Debugging tricks  

![](asset/ch2_6.png)  

### Timing the kernal
