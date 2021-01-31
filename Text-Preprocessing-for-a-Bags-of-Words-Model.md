* Mount Google Drive

`from google.colab import drive`

`drive.mount('/content/gdrive')`

* Change the current working directory to where the dataset is stored in Google Drive

`import os`

`os.chdir('/content/gdrive/My Drive/Colab Notebooks/mylanguage-models/')`

`os.getcwd()`

* Import basic packages

`import numpy as np`

`import pandas as pd`

`import matplotlib.pyplot as plt`

`%matplotlib inline`

* Install PythaiNLP

`!pip install pythainlp[full]`

* Check the version of PythaiNLP

`import pythainlp`

`print(pythainlp.__version__)`
