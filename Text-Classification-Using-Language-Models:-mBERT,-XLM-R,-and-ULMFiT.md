### Environmental Setup
1. Create a new jupyter notebook in Google Colab
* File -> New notebook
2. Change the Runtime type in Google Colab notebook to GPU
* Runtime -> Change runtime type -> Hardware accelerator: GPU -> Save
3. Check the efficiency of GPU
* Enter the following command in a code cell (https://www.bualabs.com/archives/489/nvidia-smi-gpu-monitoring-tools-gpu-utilization-memory-usage-nvidia-hardware-ep-1/)

`!nvidia-smi`

* NVIDIA-SMI stands for Nvidia System Management Interface.
* From the output, look at the 2nd and 3rd rows for **Name** column name to see type of the GPU allocated by Google Colab such as **Tesla T4**.

4. Check if **Torch** is available.

`import torch`

`torch.cuda.is_available()`

* The output should be **True**.

5. Install **Transformers**

`!pip -q install transformers`

6. Download datasets

`!pip -q install datasets`

7. Install **Simple Transformers** (-q = -quiet)

`!pip -q install simpletransformers`

8. Install **PythaiNLP**

`!pip -q install pythainlp`