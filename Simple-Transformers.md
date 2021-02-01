# Introduction

**Simple Transformers** is a Python library that acts as a wrapper for **Transformers** library by [Transformers by HuggingFace](https://huggingface.co/transformers/). It facilitates the use of pre-trained Transformers models for various tasks such as text classification.

To use Simple Transformers for text classification, perform the following steps.

**1. Install transformers and simpletransformers**

```
!pip install --quiet transformers --upgrade
!pip install --quiet simpletransformers
``` 

**2. Obtain a dataset and put into a pandas dataframe. It is recommended that the dataframe must contain two columns named 'text' and 'labels'**
```
import pandas as pd
df = pd.read_csv('dataset-file.csv')
#rename columns
df.columns = ['text', 'labels']
```

**3. Divide the dataset into 3 parts: train/test/validation**

```
#train_ratio=0.6, validation_ratio=0.2, test_ratio=0.2
from sklearn.model_selection import train_test_split
df_train_val, df_test = train_test_split(df, stratify=y, test_size=0.2, random_state=2021)
df_train, df_val = train_test_split(df_train_val, stratify=y, test_size=0.25, random_state=2021)#0.25*0.8=0.2
```

**4. Initialize ClassificationModel**

```
from simpletransformers.classification import ClassificationModel, ClassificationArgs

num_labels = df['labels'].nunique()
model_args = ClassificationArgs(num_train_epochs=1, overwrite_output_dir=True, manual_seed=42)
model = ClassificationModel(
  model_type='roberta', 
  model_name='roberta-base', 
  use_cuda=torch.cuda.is_available(), 
  num_labels=num_labels, 
  args=model_args)
```

* Note that Transformers model arguments can be defined by a dictionary as shown below or using assignment operator as used above. However, when using ClassificationArgs, we need to import it first.

```
model_args = {
   'model_type':  'roberta',
   'model_name': 'roberta-base',
   'output_dir': 'outputs/',
   'cache_dir': 'cache/',
   'fp16': True,
   'fp16_opt_level': 'O1',
   'max_seq_length': 128,
   'train_batch_size': 8,
   'eval_batch_size': 8,
   'gradient_accumulation_steps': 1,
   'num_train_epochs': 1,
   'weight_decay': 0,
   'learning_rate': 4e-5,
   'adam_epsilon': 1e-8,
   'warmup_ratio': 0.06,
   'warmup_steps': 0,
   'max_grad_norm': 1.0,
   'logging_steps': 50,
   'evaluate_during_training': False,
   'save_steps': 2000,
   'eval_all_checkpoints': True,
   'use_tensorboard': True,
   'overwrite_output_dir': False,
   'reprocess_input_data': False,
}
```

* We can change model_type and model_name in the model_args to a pre-trained language model for Thai language. For example, model_type="bert" and model_name="monsoon-nlp/bert-base-thai".
* To search for other available pre-trained Thai language models, follow the steps below.
  * Go to https://huggingface.co/
  * Perform a search using a keyword "thai"
  * Some existing Thai pre-trained language model (BERT) are:
    * puri/puri-thai-albert-cased-v115
    * monsoon-nlp/bert-base-thai
    * monsoon-nlp/thai-electra
    * ThaiUWA/gpt-2-jsh-uwa
    * ThaiUWA/gpt2test
    * ThaiUWA/py_just_rumor
  * If a multilingual language model is needed, use the keyword "multi".
    * bert-based-multilingual-uncased (created by Google)
* THaiKeras at https://thaikeras.com/ creates and distributes pre-trained Thai-BERT model for free at https://github.com/thaikeras/bert. The model from THaiKeras is also hosted in HuggingFace named, monsoon-nlp/bert-base-thai.

**5. Train the model -- In other words, fine-tune the pre-trained model (roberta-base) for text classification.**

`model.train_model(train_df)`

or

`model.train_model(train_df, show_running_loss=True, eval_df=df_val, acc=sklearn.metrics.accuracy_score)`

**6. Evaluate the model**

`result, model_outputs, wrong_preds = model.eval_model(df_val)`

**7. Compute the performance metrics, F1-score**
```
from sklearn.metrics import f1_score
predictions = []
for x in model_outputs:
    predictions.append(np.argmax(x))
print('f1 score:', f1_score(df_val['labels'], predictions))
```

**8. Make predictions on the test set and compute F1-score**

```
test_predictions, raw_outputs = model.predict(test['text'])
```

# References:

## Research articles

* N/A

## Blogs

* Simple Transformers — Introducing The Easiest Way To Use BERT, RoBERTa, XLNet, and XLM (https://towardsdatascience.com/simple-transformers-introducing-the-easiest-bert-roberta-xlnet-and-xlm-library-58bf8c59b2a3)
* Simple Transformers on Github (https://github.com/ThilinaRajapakse/simpletransformers)
* Text Classification with Simple Transformers (https://medium.com/towards-artificial-intelligence/text-classification-with-simple-transformers-a29d13358135)
* SimpleTransformers: Transformers Made Easy (https://wandb.ai/wandb/gallery/reports/SimpleTransformers-Transformers-Made-Easy--VmlldzoyNDQzNTg)
* Using Simple Transformers for Classification Specifics (https://simpletransformers.ai/docs/classification-specifics/#sub-tasks-falling-under-text-classification)
* How to use train_test_split in a variety of ways (https://stackoverflow.com/questions/24147278/how-do-i-create-test-and-train-samples-from-one-dataframe-with-pandas)