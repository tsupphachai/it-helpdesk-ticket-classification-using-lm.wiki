This project is a comparative study on Thai-English IT helpdesk ticket classification using language models
* [Ticket Classification Using mBERT with Simple Transformers](Ticket-Classification-Using-mBERT-with-Simple-Transformers)
* [Ticket Classification Using XLM-R with Simple Transformers](Ticket-Classification-Using-XLM-R-with-Simple-Transformers)
* [Ticket Classification Using ULMFiT with FastAi version 2](Ticket-Classification-Using-ULMFiT-with-FastAi-Version-2)
* [Ticket Classification Using MultiFiT with FastAi vesion 2](Ticket-Classification-Using-MultiFiT-with-FastAi-V2)

The performance of [Ticket classification using Bags-of-Words (BOW) model with TF*IDF](Bags-of-words-Model-with-TFIDF) is used as a baseline performance. 

## Technical Background
* [Transformers in NLP](Transformers-in-NLP)
* [Simple Transformers](Simple-Transformers)
* HuggingFace
* [FastAi2 in NLP](FastAi-Version2-in-NLP)
* [DataBlock API in FastAI V2](DataBlock-API-in-FastAI-V2)


## Dataset

The dataset is retrieved from IT helpdesk software application in a private company. It consists of 11,820 rows and 72 columns. Four of 72 columns are related to the pre-processing tasks, which are: 
* **Title** -- the textual description of IT-related problems sent by IT users to technical support department through emails or filled by technical support personnel from conversation with IT users on the phone.
* **Agent/Owner** -- name of a technical support personnel who has been assigned to resolved the IT-related problem.
* **Queue** -- the general type of service such as pcs-service-desk and Operation.
* **Service Category** -- pre-defined types of IT-related problems such as Identity-Account Locked, Office 365-Outlook, etc.

Four different favors of [ticket text pre-processing tasks](Ticket-Text-Preprocessing) are performed: 
* Text pre-processing + custom name removal + non-Thai and non-English character removal. 
* Text pre-processing + custom name removal + non-Thai and non-English character removal + stopword removal
* Text pre-processing + custom name removal + non-Thai and non-English character removal + stopword removal + stemming
* Text pre-processing + custom name removal + non-Thai and non-English character removal + stopword removal + stemming + Thai synonym

