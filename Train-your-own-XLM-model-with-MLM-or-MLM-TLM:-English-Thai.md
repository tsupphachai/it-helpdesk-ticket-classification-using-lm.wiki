Procedure:
1. Go to https://github.com/facebookresearch/XLM
2. Code -> Download Zip -> Unzip the downloaded file into a local directory
3. Open Anaconda-Navigator in Macbook pro -> Under Jupyter Notebook, click Launch
4. In Jupyter Notebook, browse to the unzipped folder, /path/to/XLM-master
5. In Jupyter Notebook, create a new Jupyter Notebook: New -> Python3
6. Name the file, "XLM-R for English-Thai Language Model". This file will be saved into /path/to/XLM-master folder.
7. Download English and Thai wikipedia by pasting the following code into a cell in Jupyter Notebook

`# Download and tokenize parallel data in 'data/wiki/para/en-zh.{en,th}.{train,valid,test}'`

`!./get-data-para.sh en-th`


References:
* https://github.com/facebookresearch/XLM