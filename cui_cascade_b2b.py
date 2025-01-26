import json
import random
import os
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple
# Assuming your data is in a CSV file named 'your_data.csv' in your current directory
# Replace 'your_data.csv' with the actual filename
from transformers import EncoderDecoderModel, AutoTokenizer
from typing import List
import torch
import random
import numpy as np
import evaluate

try:
  with open(r"./dataset/final_train_dataset.json", "r") as file:
    df = json.load(file)
  with open(r"./dataset/final_test_dataset.json", "r") as file:
    dftest = json.load(file)

except FileNotFoundError:
  print("Error: 'your_data.csv' not found. Please make sure the file exists in your current directory.")
except Exception as e:
  print(f"An unexpected error occurred: {e}")

all_names=[]
all_keywords=[]
for row in df:
    all_names.append(row[2])
    all_keywords+=row[1].split(', ')
all_names = list(set(all_names))
all_keywords = list(set(all_keywords))
len(all_names),all_names[0],len(all_keywords),all_keywords[0]
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID";
os.environ["CUDA_VISIBLE_DEVICES"]=","; 

class summariseDataset(Dataset):
    def __init__(self, data: List[Tuple[str, str]], tokenizer, max_length: int):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text, keywords = self.data[idx]
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_length, truncation=True, padding="max_length")
        #inputs = inputs.to('cuda')
        labels = self.tokenizer(keywords, return_tensors="pt", max_length=self.max_length, truncation=True, padding="max_length")
        #labels = labels.to('cuda')
        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": labels["input_ids"].squeeze()
        }

class allDataset(Dataset):
    def __init__(self, data: List[Tuple[str, str, str, str]], sum_tokenizer, author_tokenizer, max_length_sum: int, max_length_dis: int):
        # the data is text, keywords, author names, and author indicator
        self.data = data
        self.sumtokenizer = sum_tokenizer
        self.nametokenizer = author_tokenizer
        self.max_length_sum = max_length_sum
        self.max_length_dis = max_length_dis

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text, keywords, names, author_id = self.data[idx]
        inputs = self.sumtokenizer(text, return_tensors="pt", max_length=self.max_length_sum, truncation=True, padding="max_length")
        # inputs = inputs.to('cuda')
        labels = self.sumtokenizer(keywords, return_tensors="pt", max_length=self.max_length_sum, truncation=True, padding="max_length")
        # labels = labels.to('cuda')
        names = self.nametokenizer(names, return_tensors="pt", max_length=self.max_length_dis, truncation=True, padding="max_length")
        # names = names.to('cuda')
        ids = self.nametokenizer(author_id, return_tensors="pt", max_length=self.max_length_dis, truncation=True, padding="max_length")
        # ids = ids.to('cuda')
        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": labels["input_ids"].squeeze(),
            "names": names["input_ids"].squeeze(),
            "name_mask": names["attention_mask"].squeeze(),
            "ids": ids["input_ids"].squeeze()
        }

rouge = evaluate.load("rouge")

from transformers import EncoderDecoderModel, AutoTokenizer
from typing import List
import torch
import random
import numpy as np
import evaluate
rouge = evaluate.load("rouge")

class CascadeModel:
    def __init__(self, 
                 token_length_sum: int, 
                 token_length_dis: int, 
                 model_checkpoint:str,
                 decoder_model_checkpoint:str = None, # if None, decoder will be the same as encoder
                 summarizer_tokenizer_trainData:List=[],
                 disambiguator_tokenizer_trainData:List=[]):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.token_length_sum = token_length_sum
        self.token_length_dis = token_length_dis
        self.model_checkpoint = model_checkpoint
        if decoder_model_checkpoint is not None:
            self.decoder_model_checkpoint = decoder_model_checkpoint
        else:
            self.decoder_model_checkpoint = self.model_checkpoint

        self.summarizer = EncoderDecoderModel.from_encoder_decoder_pretrained(self.model_checkpoint,
                                                                              self.decoder_model_checkpoint)
        self.summarizer_tokenizer = AutoTokenizer.from_pretrained(self.model_checkpoint, 
                                                                  model_max_length = self.token_length_sum)
        if not summarizer_tokenizer_trainData:
            self.summarizer_tokenizer = self.tokenizer_init(self.summarizer_tokenizer,summarizer_tokenizer_trainData)
        self.summarizer = self.encoder_decoder_init(self.summarizer,self.summarizer_tokenizer)
        
        
        self.disambiguator = EncoderDecoderModel.from_encoder_decoder_pretrained(self.model_checkpoint,
                                                                              self.decoder_model_checkpoint)
        self.disambiguator_tokenizer = AutoTokenizer.from_pretrained(self.model_checkpoint, 
                                                                     model_max_length = self.token_length_dis)
        if not disambiguator_tokenizer_trainData:
            self.disambiguator_tokenizer = self.tokenizer_init(self.disambiguator_tokenizer,disambiguator_tokenizer_trainData)
        self.disambiguator = self.encoder_decoder_init(self.disambiguator,self.disambiguator_tokenizer)

    def encoder_decoder_init(self,model:EncoderDecoderModel,tokenizer:AutoTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.model.config.decoder_start_token_id = tokenizer.cls_token_id
        self.model.config.eos_token_id = tokenizer.sep_token_id
        self.model.config.pad_token_id = tokenizer.pad_token_id
        self.model.config.vocab_size = self.model.config.encoder.vocab_size
        self.model.generation_config.decoder_start_token_id = tokenizer.cls_token_id
        self.model.config.max_length = 142
        self.model.config.min_length = 56
        self.model.config.no_repeat_ngram_size = 3
        self.model.config.early_stopping = True
        self.model.config.length_penalty = 2.0
        self.model.config.num_beams = 4
        return self.model
    
    def tokenizer_init(self,tokenizer:AutoTokenizer,raw_dataset:List):
        self.tokenizer = tokenizer
        self.raw_dataset = random.shuffle(raw_dataset)
        max_iter = 1000 # limit to max 1000 for number of tokens in each raw instance
        vocab_size = 52000 # default, could be set to a bigger number
        training_corpus = (self.raw_dataset[i : i + max_iter]
                                    for i in range(0, len(self.raw_dataset), max_iter))
        self.tokenizer = self.tokenizer.train_new_from_iterator(training_corpus, vocab_size)
        return self.tokenizer
    
    def summarize(self, text: str, keywords: str) -> str:
        inputs = self.summarizer_tokenizer(text, return_tensors="pt", truncation=True)
        inputs = inputs.to('cuda')
        summary_ids = self.summarizer.generate(inputs["input_ids"], length_penalty=2.0, num_beams=4, early_stopping=True)
        return self.summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    def disambiguate(self, author: str, keywords: str) -> str:
        input_text = f"Author: {author}\nKeywords: {keywords}"
        inputs = self.disambiguator_tokenizer(input_text, return_tensors="pt",  truncation=True)
        inputs = inputs.to('cuda')
        output_ids = self.disambiguator.generate(inputs["input_ids"], num_beams=4, early_stopping=True)
        return self.disambiguator_tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def process(self, text: str, keywords: str, author: str) -> str:
        keywords = self.summarize(text, keywords)
        return self.disambiguate(author, keywords)

    def train_summarizer(self, train_data: List[Tuple[str, str]], epochs: int, batch_size: int, learning_rate: float):
        dataset = summariseDataset(train_data, self.summarizer_tokenizer, max_length=self.token_length_sum)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.summarizer.parameters(), lr=learning_rate)

        self.summarizer.to(self.device)
        self.summarizer.train()
        for epoch in range(epochs):
            for batch in dataloader:
                optimizer.zero_grad()
                outputs = self.summarizer(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                loss = outputs.loss
                loss.backward()
                optimizer.step()
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")

    def train(self, train_data: List[Tuple[str, str, str, str]], epochs: int, batch_size: int, learning_rate: float):
        dataset = allDataset(train_data, self.summarizer_tokenizer, self.disambiguator_tokenizer,
                             max_length_sum=self.token_length_sum,max_length_dis=self.token_length_dis)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        summarizer_optimizer = torch.optim.AdamW(self.summarizer.parameters(), lr=learning_rate)
        disambiguator_optimizer = torch.optim.AdamW(self.disambiguator.parameters(), lr=learning_rate)

        for epoch in range(epochs):
            print("start Epoch {epoch+1}/{epochs}")
            self.summarizer.to(self.device)
            self.disambiguator.to(self.device)
            self.summarizer.train()
            self.disambiguator.train()
            total_loss = 0

            for batch in dataloader:
                # Train summarizer
                summarizer_optimizer.zero_grad()
                summarizer_outputs = self.summarizer(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                summarizer_loss = summarizer_outputs.loss
                summarizer_loss.backward()
                summarizer_optimizer.step()

                # Generate keywords using the trained summarizer
                with torch.no_grad():
                    keyword_ids = self.summarizer.generate(
                        batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        max_length=50,
                        num_beams=4,
                        early_stopping=True
                    )
                # keywords = self.summarizer_tokenizer.batch_decode(keyword_ids, skip_special_tokens=True)

                # # Prepare input for disambiguator
                # author_keyword_input = [f"Author: {author}\nKeywords: {kw}" for author, kw in zip(batch["names"], keywords)]
                # disambiguator_inputs = self.disambiguator_tokenizer(author_keyword_input, return_tensors="pt", padding=True, truncation=True)
                # disambiguator_inputs = disambiguator_inputs.to('cuda')

                # keyword_ids = keyword_ids.cpu()
                # disambiguator_inputs = [author+kw for author, kw in zip(batch["names"].cpu(), keyword_ids)]
                # pad_zero = [0] * keyword_ids.shape[1]
                # name_ids = [id+pad_zero for id in batch["ids"].cpu()]
                # pad_one = [1] * keyword_ids.shape[1]
                # name_mask = [id+pad_one for id in batch["name_mask"].cpu()]

                # disambiguator_inputs = disambiguator_inputs.to('cuda')
                # name_ids = torch.tensor(name_ids).to('cuda')
                # name_mask = torch.tensor(name_mask).to('cuda')

                disambiguator_inputs = torch.cat((batch['names'], keyword_ids), 1)

                h, w = keyword_ids.shape
                pad_tensor = torch.zeros([h, w], dtype=torch.int32)
                disambiguator_inputs = disambiguator_inputs.to(self.device)
                pad_tensor = pad_tensor.to(self.device)
                batch["ids"] = torch.cat((batch['ids'], pad_tensor), 1)

                pad_tensor1 = torch.ones([h, w], dtype=torch.int32)
                pad_tensor1 = pad_tensor.to(self.device)
                batch["name_mask"] = torch.cat((batch['name_mask'], pad_tensor1), 1)
                batch["ids"] = batch["ids"].to(self.device)
                batch["name_mask"] = batch["name_mask"].to(self.device)

                # print(batch['names'].shape)
                # print(disambiguator_inputs.shape)
                # print(batch['ids'].shape)
                # print(batch["name_mask"].shape)

                # Train disambiguator
                disambiguator_optimizer.zero_grad()
                disambiguator_outputs = self.disambiguator(
                    input_ids=disambiguator_inputs,
                    attention_mask=batch["name_mask"],
                    labels=batch["ids"]
                )
                # disambiguator_outputs = self.disambiguator(
                #     input_ids=disambiguator_inputs,
                #     attention_mask=name_mask,
                #     labels=name_ids
                # )
                disambiguator_loss = disambiguator_outputs.loss
                disambiguator_loss.backward()
                disambiguator_optimizer.step()

                total_loss += summarizer_loss.item() + disambiguator_loss.item()

            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")

    def evaluate(self, eval_data: List[Tuple[str, str, str, str]]):
        dataset = allDataset(eval_data, self.summarizer_tokenizer, self.disambiguator_tokenizer,
                             max_length_sum=self.token_length_sum,max_length_dis=self.token_length_dis)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        sumResult=None
        for batch in dataloader:
            with torch.no_grad():
                keyword_ids = self.summarizer.generate(
                        batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        max_length=50,
                        num_beams=4,
                        early_stopping=True
                    )
            # keywords = self.summarizer_tokenizer.batch_decode(keyword_ids, skip_special_tokens=True)
            # author_keyword_input = [f"Author: {author}\nKeywords: {kw}" for author, kw in zip(batch["names"], keywords)]
            # disambiguator_inputs = self.disambiguator_tokenizer(author_keyword_input, return_tensors="pt", padding=True, truncation=True)
            disambiguator_inputs = torch.cat((batch['names'], keyword_ids), 1)

            h, w = keyword_ids.shape
            pad_tensor = torch.zeros([h, w], dtype=torch.int32)
            disambiguator_inputs = disambiguator_inputs.to(self.device)
            pad_tensor = pad_tensor.to(self.device)
            batch["ids"] = torch.cat((batch['ids'], pad_tensor), 1)

            pad_tensor1 = torch.ones([h, w], dtype=torch.int32)
            pad_tensor1 = pad_tensor.to(self.device)
            batch["name_mask"] = torch.cat((batch['name_mask'], pad_tensor1), 1)
            batch["ids"] = batch["ids"].to(self.device)
            batch["name_mask"] = batch["name_mask"].to(self.device)

            disambiguator_inputs = disambiguator_inputs.to(self.device)
            with torch.no_grad():
                predictions = self.disambiguator.generate(
                        disambiguator_inputs,
                        attention_mask=batch["name_mask"],
                        max_length=50,
                        num_beams=4,
                        early_stopping=True
                    )

            labels = batch["ids"]
            predictions = predictions.cpu().numpy()
            predictions = np.where(predictions != -100, predictions, self.disambiguator_tokenizer.pad_token_id)
            decoded_preds = self.disambiguator_tokenizer.batch_decode(predictions, skip_special_tokens=True)
            labels = labels.cpu().numpy()
            labels = np.where(labels != -100, labels, self.disambiguator_tokenizer.pad_token_id)
            decoded_labels = self.disambiguator_tokenizer.batch_decode(labels, skip_special_tokens=True)

            result = rouge.compute(predictions=decoded_preds, references=decoded_labels,  use_aggregator=False)
            if sumResult is not None:
              sumResult["rouge1"][0]=result["rouge1"][0]+sumResult["rouge1"][0]
              sumResult["rouge2"][0]=result["rouge2"][0]+sumResult["rouge2"][0]
              sumResult["rougeL"][0]=result["rougeL"][0]+sumResult["rougeL"][0]
              sumResult["rougeLsum"][0]=result["rougeLsum"][0]+sumResult["rougeLsum"][0]
            else:
              sumResult=result
            #{'rouge1': [1.0], 'rouge2': [1.0], 'rougeL': [1.0], 'rougeLsum': [1.0]}
            #result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True, use_aggregator=False)
            print(decoded_preds)
            print(" vssssssssssssssssssssssssssss ")
            print(decoded_labels)
            print(result)
            print(sumResult)
            prediction_lens = [np.count_nonzero(pred != self.disambiguator_tokenizer.pad_token_id) for pred in predictions]
            sumResult["gen_len"] = np.mean(prediction_lens)
        return (sumResult)
        
cascade_model = CascadeModel(token_length_sum=128, token_length_dis=128,
                             model_checkpoint="bert-base-uncased",
                             summarizer_tokenizer_trainData=all_keywords,
                             disambiguator_tokenizer_trainData=all_names)
import random
traindata = random.sample(df, 4000)
cascade_model.train(traindata, 4, 2, 2e-5)

testL=400
testdata=random.choices(dftest,k=testL)
eval_score=  cascade_model.evaluate(testdata)
print(eval_score)
eval_score["rouge1"][0]=eval_score["rouge1"][0]/testL
eval_score["rouge2"][0]=eval_score["rouge2"][0]/testL
eval_score["rougeL"][0]=eval_score["rougeL"][0]/testL
eval_score["rougeLsum"][0]=eval_score["rougeLsum"][0]/testL
print(eval_score)


