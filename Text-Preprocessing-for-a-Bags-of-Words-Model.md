## Environmental setup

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

* Install PythaiNLP -- as of 31 Jan 2021, the current version installed in Google Colab is 2.2.6.

`!pip install pythainlp[full]`

* Check the version of PythaiNLP

`import pythainlp`

`print(pythainlp.__version__)`

## Data exploration

* Read the input excel file into a panda dataframe.

`df = pd.read_excel('dataset/helpdesk-tickets/All-Ticket_Created_2020-10-29_17_42_TimeZone_Asia_Bangkok.xlsx', sheet_name='Sheet1', skiprows=0);`

* Show the dimension of the data -- It should be (11820, 72)

`df.shape`

* Show the first two rows of the dataset

`df.head(2)`

* Show a list of all columns in the dataset

`df.columns`


