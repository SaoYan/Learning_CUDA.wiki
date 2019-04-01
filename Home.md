# Learning CUDA - Personal Notes

CUDA programming structure  
* allocate GPU mem  
* copy data from CPU to GPU  
* invode CUDA kernel  
* copy data from GPU back to CPU  
* destroy GPU mem  

Terms  
* host: CPU + its mem (host mem)  
* device: GPU + its mem (device mem)  
* unified mem: since CUDA 6; get access to both CPU and GPU mem using one single pointer  
* kernel: the code called from CPU and running on GPU; developers express kernels as a sequential program  


