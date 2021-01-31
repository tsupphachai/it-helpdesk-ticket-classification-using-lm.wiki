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

## Data exploration and cleaning

* Read the input excel file into a panda dataframe.

`df = pd.read_excel('dataset/helpdesk-tickets/All-Ticket_Created_2020-10-29_17_42_TimeZone_Asia_Bangkok.xlsx', sheet_name='Sheet1', skiprows=0);`

* Show the dimension of the data -- It should be (11820, 72)

`df.shape`

* Show the first two rows of the dataset

`df.head(2)`

* Show a list of all columns in the dataset

`df.columns`

### Retain columns that are related to pre-processing tasks

* Select the following four columns: Title, Agent/Owner, Queue, and Service Category.

`mydf = df[['Title', 'Agent/Owner', 'Queue', 'Service Category']].copy()`

`mydf.head()`

* Check if there is any column contains null values -- there are 11 rows in Service Category column are null.

`mydf.isnull().sum(axis=0)`

* Show rows in **Service Category** column that are Null/NaN

`mydf[mydf['Service Category'].isnull()==True]`

* Drop rows that contain Null/NaN and reset index

`mydf.dropna()`

`mydf.reset_index(drop=True)`

* Show the remaining dataset dimension -- It should be (11,809, 4).

`mydf.shape`

* Count number of unique values in each column

`mydf['Agent/Owner'].value_counts(dropna=False)`

`mydf['Queue'].value_counts(dropna=False)`

`mydf['Service Category'].value_counts(dropna=False)`

### Retain rows that are related to service desk

* Since 'Operation' in 'Queue' column is not related to service desk, these rows are not retained -- there are 11567 rows of pcs-service-desk and 242 rows of Operation tasks** 

`mydf = mydf[mydf['Queue']=='pcs-service-desk']`

* Show the value count -- the remaining number of rows is 11,567.

`mydf['Queue'].value_counts(dropna=False)`

### Investigate values in Service Category and define categorical labels for text classification.

* Show category values in Service Category column

`mydf['Service Category'].value_count(dropna=False)[0:20]`

## Text processing

do something.






