# Environmental Setup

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

`torch.is_available()`

* Install fastai2

`!pip --quiet install fastai --upgrade`

* check the version of fastai. The latest version is 2.2.5

`import fastai`

`print(fastai.__version__)`

# References:
* something