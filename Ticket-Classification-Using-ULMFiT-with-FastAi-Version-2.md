# Introduction

## Using ULMFiT FastAi2 for Text Classification can be divided into the following steps.
1. Load a pre-trained language model.
2. Load the dataset and divide it into training, test, and validation sets.
2. Fine-tune the pre-trained language model with a custom training dataset (without labels).
3. Fine-tune the classification model with a custom training set and validation set (with labels).
4. Apply the fine-tuned classification model to the test set.

## Dataloaders in Fastai V2

Fastai2 approach creates dataloaders beyond the usual input-target pairs.

Fastai2 high-level API consists of two main components: **(i) DataBlock** and **(ii) Learner**.

# Environmental Setup

* Install pythainlp -- Need to restart the runtime. Therefore, it should be the first to be installed.

`!pip install --quiet pythainlp[full]`

* Check the current version of PythaiNLP -- It should be 2.2.6.

`import pythainlp`

`print(pythainlp.__version__)`

* Mount Google Drive

`from google.colab import drive`

`drive.mount('/content/gdrive')`

* Change directory to where the dataset is stored

`import os`

`os.chdir('/content/gdrive/My Drive/Colab Notebooks/mylanguage-models')`

`os.getcwd()`

* Change runtime type in Google Colab notebook to GPU

`Runtime -> Change runtime type -> GPU`

* Check the GPU performance assigned by Google Colab using Nvidia System Management Interface

`!nvidia-smi`

* Check if torch is available -- The output should be True.

`import torch`

`torch.cuda.is_available()`

* Install fastai2

`!pip --quiet install fastai --upgrade`

* check the version of fastai. The latest version is 2.2.5

`import fastai`

`print(fastai.__version__)`



# References:

## Research articles

## Blogs
* Introduction to NLP using Fastai (https://harish3110.github.io/through-tinted-lenses/natural%20language%20processing/sentiment%20analysis/2020/06/27/Introduction-to-NLP-using-Fastai.html)
* Advanced dataloaders with fastai2 (https://towardsdatascience.com/advanced-dataloaders-with-fastai2-ecea62a7d97e)