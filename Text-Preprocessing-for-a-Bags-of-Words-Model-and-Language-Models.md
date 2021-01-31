# Environmental setup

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

# Data exploration and cleaning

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

### Investigate values in Service Category

* Show category values in Service Category column

`mydf['Service Category'].value_count(dropna=False)[0:20]`

* Split values in Service Category column using ' - ' character, resulted in two additional colummns

`mysplit_df = mydf['Service Category'].str.split(' - ', n=1, expand=True)`

* Rename two new columns

`mysplit_df.columns = ['MainCategory', 'SubCategory']`

* Concatenate two new columns with the original mydf dataframe

`mydf = pd.concat([mydf, mysplit_df], axis=1)`

* Check the result of concatenation.

`mydf.head()`

* Display frequency counts for the value in **MainCategory** column

`mydf['MainCategory'].value_counts(dropna=False)`

* Display frequency counts for the value in **SubCategory** column

`mydf['SubCategory'].value_counts(dropna=False)`

* **Notes:** 
  * Each value in SubCategory columns is under one of values in MainCategory column. For example, Account Locked in SubCategory column is a type of Identity in MainCategory column.
  * There are 14 different values in MainCategory columns such as Identity, Computers, Applications, Office 365, Printer/MFD, Network, Others, FSI, Mobile, Ops Win, Data, Ops NW, SM, and Ops Linux. The most frequent value is Identity, and the least frequent value is Ops Linux.
  * There are 66 different values in SubCategory column. The most frequent value is Account Locked, and the least frequent value is OneNote.
  * Since there are too many values in SubCategory column, values in MainCategory column are used as categorical labels.

### Define categorical labels for text classification -- Seven categorical labels are defined.

* Combine 'Others', 'Data', 'Ops Win', 'Ops NW', 'Ops Linux', 'SM', and np.NaN (if existed) in MainCategory into a single category and name it 'OutOfScope'. Put existing categories and the newly-defined category into a new 'Target' column.

`mydf['Target'] = mydf['MainCategory'].replace(to_replace=['Others', 'FSI', 'Mobile', 'Ops Win', 'Data', 'Ops NW', 'SM', 'Ops Linux', np.NaN], value='OutOfScope')`

* Show frequency counts of each category after the combination

`mydf['Target'].value_counts(dropna=False)`

* **Notes:** the result of frequency counts is shown below.
   * Identity 3133
   * Computers 2471
   * Applications 2230
   * Office 365 1963
   * Printer/MFD 807
   * Network 489
   * OutOfScope 474

* Display the first 5 rows again

`mydf.head()`

* Drop unused columns, 'Service Category', 'MainCategory', 'SubCategory', 'Queue', and 'Agent/Owner', from the dataframe

`mydf.drop(['Service Category', 'MainCategory', 'SubCategory', 'Queue', 'Agent/Owner'], axis=1, inplace=True)`

* Display the first 5 rows again -- There should be two remaining columns which are '**Title**' and '**Target**' column.

`mydf.head()`

# Text processing

### Import and download necessary packages

* Import nltk packages

`import re`

`import nltk`

`from nltk import word_tokenize`

`from nltk.corpus import words`

`from nltk.corpus import stopwords`

`from nltk.stem import PorterStemmer`

`from nltk.stem import WordNetLemmatizer`

`from datetime import datetime as dt`

* Download some word datasets

`nltk.download('popular')`

`nltk.download('punkt')`

`nltk.download('words')`

`nltk.download('stopwords')#For English stopwords`

* Import PythaiNLP packages

`import pythainlp`

`from pythainlp import word_tokenize`

`from pythainlp.corpus.common import thai_stopwords #For Thai stopwords`

`from pythainlp.corpus import wordnet`

## Clean computer names and employee names

### Create a list of computer names.

* Read a list of computer names from a file

`filename = 'dataset/helpdesk-tickets/Computer-Name-Cleaned.csv'`

`with open(filename) as f:`

> `lines = f.read().splitlines()`

`print(lines)`

* Select computer names from the list variable -- the first word is 'Name'. So, it is not included in custom_names.

`custom_names = lines[1:]`

* Check data type of custom_names -- type is a list

`type(custom_names)`

* Show size of custom_names -- number of computer names are 685.

`len(custom_names)`

### Create a list of employee names.

* Set filename path

`filename = 'dataset/helpdesk-tickets/User-FullName-Ori.csv'`

* Create a regex pattern for non-Thai and non-English characters

`pattern = re.compile(r"[^\u0E00-\u0E7Fa-zA-Z' ]|^'|'$|''")`

* Read data from the file and replace any non-Thai and non-English character with an empty character

`with open(filename) as f:`
`> lines = [re.sub(pattern, '', line).lower().strip().split() for line in f]`

* Convert 2d list to 1d list

`from itertools import chain`

`flatten_list = list(chain.from_iterable(lines)) #convert 2d list to 1d list`

`print(flatten_list)`

* Check size of the flatten_list -- It should be 18,166 words

len(flatten_list)

### Merge a list of computer names and a list of employee names together.

* Merge two lists together -- the total number of words is 18,850.

`custom_names.extend(flatten_list[1:])`

`len(custom_names)`

* Remove names whose length is less than 2 characters

`custom_names = [x for x in custom_names if len(x)>=2]`

* Remove duplicate names 

`custom_names = set(custom_names)`

* Check the remaining number of custom words -- It should be 8,372 words remaining.

`len(custom_names)`

### Directly replace computer names and employee names in **Title** column with an empty character and put them into a new column named **Custom_Title**.
* **Notes**
   * It is better to replace computer names and employee names directly at the title text rather than do it in the pre-processing function.
   * The reason is that Thai tokenzier may split names incorrectly.

* Remove computer names and employee names in text in Title column and put the replaced text in Custom_Title column

`regex = re.compile('|'.join(map(re.escape, custom_names)))`

`mydf['Custom_Title'] = [regex.sub('', title.lower()) for title in mydf['Title']]`

* Check the result

`mydf.loc[6051, ['Title', 'Custom_Title']]`

`mydf[['Title', 'Custom_Title']].head()`

## Clean URL

* Create URL regex pattern

`regex = re.compile(r'(https?://[A-Za-z0-9./]+|www[\d]?\.[^ ]+)')`

* Check URL pattern by searching for rows in Custom_Title that contain URL

`mydf[mydf['Custom_Title'].str.contains(re.compile(regex))==True].head()`

* Replace URL in Custom_Title with an empty characters

`mydf['Custom_Title'] = [regex.sub('', title.lower()) for title in mydf['Custom_Title']]`

* Recheck the result by searching for rows in Custom_Title that contain URL -- It should be none.

`mydf[mydf['Custom_Title'].str.contains(re.compile(regex))==True].head()`


## Clean Non-Thai and Non-English characters

* Create a regular expression pattern for non-Thai and non-English characters

`regex = re.compile(r"[^\u0E00-\u0E7Fa-zA-Z' ]|^'|'$|''")`

* Replace non-Thai and non-English characters in Custom_Title with an empty character

`mydf['Custom_Title'] = [regex.sub('', title.lower()) for title in mydf['Custom_Title']]`

* Check the result by finding if there is any row containing non-Thai or non-English character -- It should be none.

`mydf[mydf['Custom_Title'].str.contains(re.compile(regex))==True].head()`

### Save the pre-processed text at this stage into a file (Stage-01: Pre-processing without removing Thai and English stopwords)

`mydf.to_csv('dataset/helpdesk-tickets/it-helpdesk-ticket-pre-processed-stage01-31Jan2021.csv', index=False, sep=',', header=True)`

## Construct all stopwords from Thai stopwords and English stopwords

* Construct Thai and English stopwords

`th_stop = set(thai_stopwords()) # From pythainlp`

`en_stop = set(stopwords.words('english') # From nltk`

* Show sizes of th_stop and en_stop -- 179 for English stopwords and 1030 for Thai stopwords

`len(th_stop)`

`len(en_stop)`

* Combine th_stop and en_stop together -- the combined number of stopwords is 1209.

`all_stop = th_stop.union(en_stop)`

`len(all_stop)`

* Show the first 10 words in all_stop

`list(all_stop)[:10]`

## Define preprocess_text functions

### Instantiate some objects

`porter = PorterStemmer()`

`wn_lemmatizer = WordNetLemmatizer()`

`custom_stop=set([]) # We already remove custom computer names and employee names`

### Define preprocess text without stemming

```
def preprocess_text_without_stemming(raw_text):

  words = word_tokenize(raw_text.lower(), engine='newmm')

  # Remove Thai, English, and user-defined stopwords
  meaningful_words = [w for w in words if not w in th_stop and 
  	not w in en_stop and not w in custom_stop]

  cleaned_word_list = " ".join(filter(None, meaningful_words))
  return cleaned_word_list
```

### Define preprocess text with stemming

```
def preprocess_text_with_stemming(raw_text):

  words = word_tokenize(raw_text.lower(), engine='newmm')

  # Remove Thai, English, and user-defined stopwords

  meaningful_words = [w for w in words if not w in th_stop and 
  	not w in en_stop and not w in custom_stop]

  stemmed_words = [porter.stem(w) for w in meaningful_words if len(w.strip())>1]

  #lemmatized_words = [wn_lemmatizer.lemmatize(w) for w in meaningful_words]

  #Select either stemming or lemmatizing

  cleaned_word_list = " ".join(filter(None, stemmed_words))

  return cleaned_word_list
```

### Define preprocess text with stemming and thai synonym

```
def preprocess_text_with_stemming_and_thai_synonym(raw_text):

  words = word_tokenize(raw_text.lower(), engine='newmm')

  # Remove Thai, English, and user-defined stopwords
  meaningful_words = [w for w in words if not w in th_stop and 
  	not w in en_stop and not w in custom_stop]

  stemmed_words = [porter.stem(w) for w in meaningful_words if len(w.strip())>1]
  #lemmatized_words = [wn_lemmatizer.lemmatize(w) for w in meaningful_words]

  #Find Thai synonymous word
  syn_words=[]

  for w in stemmed_words:
      w_syn = wordnet.synsets(w)
      if (len(w_syn)>0) and (len(w_syn[0].lemma_names('tha'))>0):
          syn_words.append(w_syn[0].lemma_names('tha')[0])
      else:
          if len(w)>0: syn_words.append(w)
  
  cleaned_word_list = " ".join(filter(None, syn_words))
  return cleaned_word_list
```

## Perform text pre-processing without stemming words and save the result into a file

```
mydf['Processed_Title'] = mydf['Custom_Title'].map(lambda x: preprocess_text_without_stemming(x))
mydf.to_csv('dataset/helpdesk-tickets/it-helpdesk-ticket-pre-processed-stop-removal-without-stemming-31Jan2021.csv', index=False, sep=',', header=True)
```

## Perform text pre-processing with stemming words and save the result into a file

```
mydf['Processed_Title'] = mydf['Custom_Title'].map(lambda x: preprocess_text_with_stemming(x))
mydf.to_csv('dataset/helpdesk-tickets/it-helpdesk-ticket-pre-processed-stop-removal-with-stemming-31Jan2021.csv', index=False, sep=',', header=True)
```

## Perform text pre-processing with stemming words and Thai synonym and save the result into a file

```
mydf['Processed_Title'] = mydf['Custom_Title'].map(lambda x: preprocess_text_with_stemming_and_thai_synonym(x))
mydf.to_csv('dataset/helpdesk-tickets/it-helpdesk-ticket-pre-processed-stop-removal-with-stemming-and-thai-synonym-31Jan2021.csv', index=False, sep=',', header=True)
```








