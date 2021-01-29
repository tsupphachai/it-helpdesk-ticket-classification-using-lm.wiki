### Setting up an environment

**1. Create a new jupyter notebook in Google Colab**
* File -> New notebook

**2. Connect to Google Drive**

`from google.colab import drive`

`drive.mount('/content/gdrive')`

**3. Change directory where the the dataset is located.**

`import os`

`os.chdir('/content/gdrive/My Drive/Colab Notebooks/fastaiV1/Thai-Wiki-Language-Model-Using-FastaiV1')`

`os.getcwd()`

**4. Change the Runtime type in Google Colab notebook to GPU**
* Runtime -> Change runtime type -> Hardware accelerator: GPU -> Save

**5. Check the efficiency of GPU**
* Enter the following command in a code cell (https://www.bualabs.com/archives/489/nvidia-smi-gpu-monitoring-tools-gpu-utilization-memory-usage-nvidia-hardware-ep-1/)

`!nvidia-smi`

* NVIDIA-SMI stands for Nvidia System Management Interface.
* From the output, look at the 2nd and 3rd rows for **Name** column name to see type of the GPU allocated by Google Colab such as **Tesla T4**.

**6. Check if Torch is available.**

`import torch`

`torch.cuda.is_available()`

* The output should be **True**.

**7. Install Transformers**

`!pip -q install transformers`

**8. Download datasets**

`!pip -q install datasets`

**8. Install Simple Transformers (-q = -quiet)**

`!pip -q install simpletransformers`

**10. Install PythaiNLP**

`!pip -q install pythainlp`

### Preparing a dataset
* A dataset will be divided into three parts: **train**, **validation**, and **test**.
* The dataset must contains two columns named "**text**" and "**labels**". 
* Values in the "labels" column must be integer.

**1. Import Python basic packages**

`import numpy as np`

`import pandas as pd`

`import matplotlib.pyplot as plt`

`%matplotlib inline`

**2. Read the data file into a panda dataframe**

`df = pd.read_csv('it-ticket-pre-processed-19Dec2020.csv')`

`df.head()`

**3. Select only Processed_Title and Target columns**

`mydf = df.loc[:, ['Processed-Title', 'Target']].copy()`

`mydf.shape`

**4. Change the class labels distribution**

`mydf['Target'].value_counts(dropna=False)`

**5. Map textual class labels to numbers**

`scale_mapper = {'Identity':0, 'Computers':1, 'Applications':2, 'Office 365':3, 'Printer/MFD':4, 'Network':5, 'OutOfScope':6}`

`mydf['Target'] = mydf['Target'].replace(scale_mapper)`

`mydf['Target'].value_counts(dropna=False)`

**6. Eliminate rows that contain 'NaN'**

`mydf = mydf[mydf['Custom_Title'].notna()]`

`mydf.shape`

**7. Eliminate rows where the number of words is less than two.**

`mydf = mydf[mydf['Custom_Title'].str.split('\s+').map(len) >= 2]`

`mydf.shape`

**8. Rename Custom_Title and Target columns to text and labels, respectively.**

`mydf.columns = ['text', 'labels']`

`mydf.columns`

**3. Divide the dataframe into train_df and test_df**

`import pandas as pd`

`from sklearn.model_selection import train_test_split`

`train_df, test_df = train_test_split(mydf, stratify = mydf['Target'], test_size = 0.25, random_state = 2021)`

`train_df.shape, test_df.shape`

**4. Divide the train_df set into train and val**

`train, val = train_test_split(train_df, test_size=0.15, random_state=2021)`

### References:
* NVIDIA-SMI (Nvidia System Management Interface) at https://www.bualabs.com/archives/489/nvidia-smi-gpu-monitoring-tools-gpu-utilization-memory-usage-nvidia-hardware-ep-1/
* Learning rate at https://www.bualabs.com/archives/618/learning-rate-deep-learning-how-to-hyperparameter-tuning-ep-1/


