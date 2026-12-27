set -eu
cd /lab/packed12
nvcc -arch=sm_121a -O3 --cubin mla_project_exl3.cu -o proj.cubin
nvcc -arch=sm_121a -O3 -DHOST_TEST -shared -Xcompiler=-fPIC mla_project_exl3.cu -o proj.so