- [GPU memory and threads](#gpu-memory-and-threads)
  - [API for GPU memory op](#api-for-gpu-memory-op)
  - [GPU thread hierarchy abstraction and memory structure](#gpu-thread-hierarchy-abstraction-and-memory-structure)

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
  * [How to compute the global thread index whintin kernel?]()  