### Setting up an environment

**1. Create a new jupyter notebook in Google Colab**
* File -> New notebook

**2. Change the Runtime type in Google Colab notebook to GPU**
* Runtime -> Change runtime type -> Hardware accelerator: GPU -> Save

**3. Check the efficiency of GPU**
* Enter the following command in a code cell (https://www.bualabs.com/archives/489/nvidia-smi-gpu-monitoring-tools-gpu-utilization-memory-usage-nvidia-hardware-ep-1/)

`!nvidia-smi`

* NVIDIA-SMI stands for Nvidia System Management Interface.
* From the output, look at the 2nd and 3rd rows for **Name** column name to see type of the GPU allocated by Google Colab such as **Tesla T4**.

**4. Check if Torch is available.**

`import torch`

`torch.cuda.is_available()`

* The output should be **True**.

**5. Install Transformers**

`!pip -q install transformers`

**6. Download datasets**

`!pip -q install datasets`

**7. Install Simple Transformers (-q = -quiet)**

`!pip -q install simpletransformers`

**8. Install PythaiNLP**

`!pip -q install pythainlp`

### Preparing a dataset
* A dataset will be divided into three parts: **train**, **validation**, and **test**.
* The dataset must contains two columns named "**text**" and "**labels**". 
* Values in the "labels" column must be integer.

**1. Import Python basic packages**

`import os`

`import numpy as np`

`import pandas as pd`

`import matplotlib.pyplot as plt`

`%matplotlib inline`

**2. Read the data file into a panda dataframe**

`df = pd.read_excel('ticket-dataset.xlsx')`

**3. Divide the dataframe into train_df and test_df**

`import pandas as pd`

`from sklearn.model_selection import train_test_split`

`train_df, test_df = train_test_split(df, test_size=0.15, random_state=2021)`

**4. Divide the train_df set into train and val**

`train, val = train_test_split(train_df, test_size=0.15, random_state=2021)`


