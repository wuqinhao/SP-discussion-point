import pickle

import pandas as pd
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer
import evaluate
import numpy as np
from transformers import AutoTokenizer, DistilBertTokenizer, DistilBertForSequenceClassification, AutoModelForSequenceClassification
import torch
from transformers import BartForConditionalGeneration, BartTokenizer
from torch.utils.data import Dataset, DataLoader
import os
os.environ["TOKENIZERS_PARALLELISM"] = "true"

with open(r'./dataset/pure_NLM.pickle', 'rb') as handle:
    df = pickle.load(handle)
rouge = evaluate.load("rouge")

trainList = []
dummyTrain = []
dummyLabel = []
i=0


for piece in df['train']:
    # if i >0:
    #     break
    tokenized_dict = {}
    dummy = {}
    # tokenized_dict.update({'authors':tokenizer(piece["authors"], padding='max_length', truncation=False)['input_ids']})
    # tokenized_dict.update({'pmid':tokenizer(piece["pmid"], padding='max_length', truncation=False)['input_ids']})
    # tokenized_dict.update({'title':tokenizer(piece["title"], padding='max_length', truncation=False)['input_ids']})
    # tempList1 = []
    # tempList2 = []
    # tempList3 = []
    for item, KW in zip(piece['abstract'], piece['abstract_KW']):
        # a = tokenizer(item, padding='max_length', truncation=False)['input_ids']
        # b = tokenizer(KW, padding='max_length', truncation=False)['input_ids']
        # tempList1.append(a)
        # tempList2.append(b)
        # tempList3.append(match_KW(a,b))
        dummyTrain.append("Summerize: "+item)
        # dummyLabel.append(match_KW(a,b))
        dummyLabel.append(KW)
    # tokenized_dict.update({'abstract':tempList1})
    # tokenized_dict.update({'abstract_KW':tempList2})
    # tokenized_dict.update({'label_a':tempList3})

    # tempList4 = []
    # tempList5 = []
    # tempList6 = []
    for item, KW in zip(piece['paragraph'], piece['paragraph_KW']):
        # a = tokenizer(item, padding='max_length', truncation=False)['input_ids']
        # b = tokenizer(KW, padding='max_length', truncation=False)['input_ids']
        # tempList4.append(a)
        # tempList5.append(b)
        # tempList6.append(match_KW(a,b))
        dummyTrain.append("Summerize: "+item)
        # dummyLabel.append(match_KW(a,b))
        dummyLabel.append(KW)
    # tokenized_dict.update({'paragraph':tempList4})
    # tokenized_dict.update({'paragraph_KW':tempList5})
    # tokenized_dict.update({'label_p':tempList6})
    
dummyTest=dummyTrain[2000:-1]
dummyTrain=dummyTrain[0:2000]
dummyTestLabel = dummyLabel[2000:-1]
dummyLabel=dummyLabel[0:2000]

class SummarizationDataset(Dataset):
    def __init__(self, texts, summaries, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.texts = texts
        self.summaries = summaries
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        summary = self.summaries[idx]

        inputs = self.tokenizer(text, truncation=True, max_length=self.max_length, padding='max_length', return_tensors='pt')
        targets = self.tokenizer(summary, truncation=True, max_length=self.max_length, padding='max_length', return_tensors='pt')

        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': targets['input_ids'].squeeze()
        }

# Load model and tokenizer
model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')
tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn',model_max_length=256)

# Prepare your dataset
# texts = ["Your input texts here", "some other stuff"]
# summaries = ["target", "other"]
dataset = SummarizationDataset(dummyTrain, dummyLabel, tokenizer, max_length=256)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)


optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item()}")

tempList1 = []
tempList2 = []
for text, kw in zip(dummyTest, dummyTestLabel):
    # if i >0:
    #     break

    a = tokenizer(text, padding="max_length", truncation=False)['input_ids']
    b = tokenizer(kw, padding="max_length", truncation=False)['input_ids']
    tempList1.append(a)
    tempList2.append(b)


trainDF = pd.DataFrame({'input_ids':tempList1,'labels':tempList2})

from datasets import Dataset, DatasetDict
tds = Dataset.from_pandas(trainDF)
vds = Dataset.from_pandas(trainDF)

ds = DatasetDict()

ds['train'] = tds
ds['validation'] = vds

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)

    prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in predictions]
    result["gen_len"] = np.mean(prediction_lens)

    return {k: round(v, 4) for k, v in result.items()}

training_args = Seq2SeqTrainingArguments(
    output_dir="my_awesome_billsum_model",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=8,
    predict_with_generate=True,
    # fp16=True, #change to bf16=True for XPU
    # push_to_hub=True,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=ds['train'],
    eval_dataset=ds['validation'],
    processing_class=tokenizer,
    # data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.evaluate()
