import json
import random
# Assuming your data is in a CSV file named 'your_data.csv' in your current directory
# Replace 'your_data.csv' with the actual filename
try:
  with open(r"./dataset/final_train_dataset.json", "r") as file:
    df = json.load(file)
  with open(r"./dataset/final_test_dataset.json", "r") as file:
    dftest = json.load(file)

except FileNotFoundError:
  print("Error: 'your_data.csv' not found. Please make sure the file exists in your current directory.")
except Exception as e:
  print(f"An unexpected error occurred: {e}")
  
import json
import torch
import pickle
from torch.utils.data import Dataset, DataLoader
#from transformers import BartForConditionalGeneration, BartTokenizer
#from transformers import T5Tokenizer, T5ForConditionalGeneration
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from typing import List, Tuple
import numpy as np
import torch.nn as nn

random.seed=(13)
trainData = random.choices(df,k=4000)
testL=400
evalData=random.choices(dftest,k=testL)

import os
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(device)
if torch.cuda.is_available():
    torch.cuda.manual_seed(2809)
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda:0')
    ngpus = torch.cuda.device_count()
    print("Using {} GPU(s)...".format(ngpus))
    torch.cuda.empty_cache()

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
        self.device = torch.device('cuda')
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
        inputs = inputs.to(self.device)
        labels = self.sumtokenizer(keywords, return_tensors="pt", max_length=self.max_length_sum, truncation=True, padding="max_length")
        labels = labels.to(self.device)
        names = self.nametokenizer(names, return_tensors="pt", max_length=self.max_length_dis, truncation=True, padding="max_length")
        names = names.to(self.device)
        ids = self.nametokenizer(author_id, return_tensors="pt", max_length=self.max_length_dis, truncation=True, padding="max_length")
        ids = ids.to(self.device)
        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": labels["input_ids"].squeeze(),
            "names": names["input_ids"].squeeze(),
            "name_mask": names["attention_mask"].squeeze(),
            "ids": ids["input_ids"].squeeze()
        }

class CascadeBartModel:
    def __init__(self, token_length_sum: int, token_length_dis: int,
                 model_checkpoint:str):
        self.device = torch.device('cuda')
        self.token_length_sum = token_length_sum
        self.token_length_dis = token_length_dis
        self.summarizer = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)
        self.summarizer_tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, model_max_length = self.token_length_sum)
        #self.summarizer = self.summarizer.to(self.device)
        #self.summarizer_tokenizer = self.summarizer_tokenizer.to(self.device)

        self.disambiguator = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)
        self.disambiguator_tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, model_max_length = self.token_length_dis)
        #self.disambiguator = self.disambiguator.to(self.device)
        #self.disambiguator_tokenizer = self.disambiguator_tokenizer.to(self.device)
        self.loss_record = []
        # print("now __init__")

    def summarize(self, text: str, keywords: str) -> str:
        inputs = self.summarizer_tokenizer(text, return_tensors="pt", truncation=True)
        inputs = inputs.to(self.device)
        summary_ids = self.summarizer.generate(inputs["input_ids"], length_penalty=2.0, num_beams=4, early_stopping=True)
        return self.summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    def disambiguate(self, author: str, keywords: str) -> str:
        input_text = f"Author: {author}\nKeywords: {keywords}"
        inputs = self.disambiguator_tokenizer(input_text, return_tensors="pt",  truncation=True)
        inputs = inputs.to(self.device)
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
                optimizer.zero_grad(set_to_none=True)
                outputs = self.summarizer(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                loss = outputs.loss
                loss.backward()
                optimizer.step()
            # print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")

    def train(self, train_data: List[Tuple[str, str, str, str]], epochs: int = 3, 
              batch_size: int = 64,
              learning_rate: float = 1e-5, 
              betas: Tuple[float, float] = [0.9, 0.999], 
              weight_decay: float = 0.01):
        dataset = allDataset(train_data, self.summarizer_tokenizer, self.disambiguator_tokenizer,
                             max_length_sum=self.token_length_sum,max_length_dis=self.token_length_dis)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        summarizer_optimizer = torch.optim.AdamW(self.summarizer.parameters(), 
                                                 lr=learning_rate, betas=(0.8,0.9), 
                                                 weight_decay=weight_decay)
        disambiguator_optimizer = torch.optim.AdamW(self.disambiguator.parameters(), 
                                                    lr=learning_rate)

        for epoch in range(epochs):
            print("start Epoch {epoch+1}/{epochs}")
            self.summarizer.to(self.device)
            self.disambiguator.to(self.device)
            self.summarizer.train()
            self.disambiguator.train()
            total_loss = 0

            for batch in dataloader:
                # Train summarizer
                summarizer_optimizer.zero_grad(set_to_none=True)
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
                disambiguator_optimizer.zero_grad(set_to_none=True)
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

                with torch.no_grad():
                  total_loss += summarizer_loss.item() + disambiguator_loss.item()
                  avg_loss = total_loss / len(dataloader)
                  self.loss_record.append(avg_loss)

            summarizer_optimizer.zero_grad(set_to_none=True)
            disambiguator_optimizer.zero_grad(set_to_none=True)
            # avg_loss = total_loss / len(dataloader)
            # self.loss_record.append(avg_loss)
            # print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
        del dataset, dataloader
        torch.cuda.empty_cache()
        return avg_loss # for optimization


    def cpu(self):
      self.device = 'cpu'
      self.summarizer.to(self.device)
      self.disambiguator.to(self.device)


    def evaluate(self, eval_data: List[Tuple[str, str, str, str]]):
        import evaluate # import evaluate here to avoid issue
        rouge = evaluate.load("rouge")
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
            prediction_lens = [np.count_nonzero(pred != self.disambiguator_tokenizer.pad_token_id) for pred in predictions]
            sumResult["gen_len"] = np.mean(prediction_lens)
        return (sumResult)
        
import ray
from ray import train, tune
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.optuna import OptunaSearch
#from ray.tune.search.bayesopt import BayesOptSearch
from ray.tune.search.bohb import TuneBOHB
from ray.tune.schedulers.hb_bohb import HyperBandForBOHB
from typing import List, Tuple


search_space = {
    #"epochs":tune.randint(2,5),
    #"batch_size":tune.choice([8,32,64]),
    "learning_rate":tune.loguniform(1e-6, 1e-4),
    # "beta1":tune.quniform(0.5,0.7,0.1),
    # "beta2":tune.quniform(0.6,0.8,0.1),
    "weight_decay":tune.qloguniform(1e-4, 1e-2, 5e-5),
    #"token_length_sum":tune.choice([128,256,512]),
    #"token_length_dis":tune.sample_from(lambda spec: int(spec.config.token_length_sum /2) ),
    #"token_length_sum":tune.choice([128,256,512]),
    #"token_length_dis":tune.sample_from(lambda spec: int(spec.config.token_length_sum /2) ),
}


def objective(config):
    model_checkpoint="facebook/bart-base"
    #model_checkpoint = "google-t5/t5-base"
    
    cascade_model = CascadeBartModel(token_length_sum=256, 
                            token_length_dis=128,
                            model_checkpoint=model_checkpoint)
                            # summarizer_tokenizer_trainData=all_keywords,
                            # disambiguator_tokenizer_trainData=all_names)

    loss = cascade_model.train(trainData, 
                #epochs = config["epochs"],  #for  OptunaSearch
                epochs=4,       #for BayesOptSearch
                batch_size = 8,  #for BayesOptSearch
                #batch_size = config["batch_size"], #for  OptunaSearch
                learning_rate = config["learning_rate"],
                # config["beta1"], 
                # config["beta2"], 
               weight_decay = config["weight_decay"])
    
    eval_score =  cascade_model.evaluate(evalData)
    eval_score["training_loss"] = loss 
    print(eval_score)
    train.report(eval_score)
    


#algo = OptunaSearch()
#algo = BayesOptSearch()
algo = TuneBOHB()
algo = ConcurrencyLimiter(algo, max_concurrent=2) # currently multithreading 12 units
num_samples=10 # the max samples in the search space, suggested to 20

scheduler = HyperBandForBOHB(
    time_attr="training_iteration",
    max_t=100,
    reduction_factor=4,
    stop_last_trials=False,
)  #for TuneBOHB
# Tune
tuner = tune.Tuner(
    #objective,
    tune.with_resources(tune.with_parameters(objective),
        resources={"cpu": 1, "gpu": 1}),
    tune_config=tune.TuneConfig(
        metric="training_loss",
        mode="min",
        search_alg=algo,
        scheduler=scheduler, # #for TuneBOHB
        num_samples=num_samples,
    ),
    param_space=search_space,
    run_config=train.RunConfig(
        stop={"training_iteration": 10}
    ),
)
results = tuner.fit()
results.get_best_result()
aaa=results.get_best_result()
print(aaa)
