import pickle
import nltk
import pandas as pd
from datasets import Dataset, DatasetDict
#from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer
import evaluate
import numpy as np
import transformers
from transformers import AutoTokenizer,TrainingArguments
from transformers import EncoderDecoderModel, BertTokenizer
import torch
from transformers import Seq2SeqTrainer
from dataclasses import dataclass, field
from typing import Optional

with open(r'./dataset/pure_NLM.pickle', 'rb') as handle:
    df = pickle.load(handle)
    
from transformers import AutoTokenizer
import pandas as pd
# can be applied to all bert related models
checkpoint = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
max_length = "max_length"
encoder_max_length=256
decoder_max_length=128

encoderInputId = []
encoderAttentionMask = []
decoderInputId = []
decoderAttentionMask = []
decoderLabel = []

for piece in df['train']:
    for item, KW in zip(piece['abstract'], piece['abstract_KW']):
        inputs = tokenizer(item, padding=max_length, truncation=True,max_length=encoder_max_length)
        outputs = tokenizer(KW, padding=max_length, truncation=True, max_length=decoder_max_length)
        a = inputs['input_ids']
        b = inputs['attention_mask']
        c = outputs['input_ids']   
        d = outputs['attention_mask']
        e = outputs['input_ids'].copy()
        encoderInputId.append(a)
        encoderAttentionMask.append(b)
        decoderInputId.append(c)
        decoderAttentionMask.append(d)
        decoderLabel.append(e)
    for item, KW in zip(piece['paragraph'], piece['paragraph_KW']):
        inputs = tokenizer(item, padding=max_length, truncation=True,max_length=encoder_max_length)
        outputs = tokenizer(KW, padding=max_length, truncation=True, max_length=decoder_max_length)
        a = inputs['input_ids']
        b = inputs['attention_mask']
        c = outputs['input_ids']   
        d = outputs['attention_mask']
        e = outputs['input_ids'].copy()
        encoderInputId.append(a)
        encoderAttentionMask.append(b)
        decoderInputId.append(c)
        decoderAttentionMask.append(d)
        decoderLabel.append(e)

trainDF = pd.DataFrame({
    "input_ids":encoderInputId, 
    "attention_mask":encoderAttentionMask, 
    "decoder_input_ids":decoderInputId, 
    "decoder_attention_mask":decoderAttentionMask, 
    "labels":decoderLabel
    })

tds = Dataset.from_pandas(trainDF.loc[0:100,])
vds = Dataset.from_pandas(trainDF.loc[101:151,])


ds = DatasetDict()

ds['train'] = tds
ds['validation'] = vds
print(ds)

model = EncoderDecoderModel.from_encoder_decoder_pretrained(checkpoint, checkpoint)
model = EncoderDecoderModel.from_pretrained("patrickvonplaten/bert2bert_cnn_daily_mail")
model.save_pretrained("bert2bert")



model = EncoderDecoderModel.from_pretrained("bert2bert")
# training
model.config.decoder_start_token_id = tokenizer.cls_token_id
model.config.eos_token_id = tokenizer.sep_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.config.vocab_size = model.config.encoder.vocab_size
model.generation_config.decoder_start_token_id = tokenizer.cls_token_id

model.config.max_length = 142
model.config.min_length = 56
model.config.no_repeat_ngram_size = 3
model.config.early_stopping = True
model.config.length_penalty = 2.0
model.config.num_beams = 4

rouge = evaluate.load("rouge")
def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)

    prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in predictions]
    result["gen_len"] = np.mean(prediction_lens)

    return {k: round(v, 4) for k, v in result.items()}
 
data_collator = transformers.DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

@dataclass
class Seq2SeqTrainingArguments(TrainingArguments):
    label_smoothing: Optional[float] = field(
        default=0.0, metadata={"help": "The label smoothing epsilon to apply (if not zero)."}
    )
    sortish_sampler: bool = field(default=False, metadata={"help": "Whether to SortishSamler or not."})
    predict_with_generate: bool = field(
        default=False, metadata={"help": "Whether to use generate to calculate generative metrics (ROUGE, BLEU)."}
    )
    adafactor: bool = field(default=False, metadata={"help": "whether to use adafactor"})
    encoder_layerdrop: Optional[float] = field(
        default=None, metadata={"help": "Encoder layer dropout probability. Goes into model.config."}
    )
    decoder_layerdrop: Optional[float] = field(
        default=None, metadata={"help": "Decoder layer dropout probability. Goes into model.config."}
    )
    dropout: Optional[float] = field(default=None, metadata={"help": "Dropout probability. Goes into model.config."})
    attention_dropout: Optional[float] = field(
        default=None, metadata={"help": "Attention dropout probability. Goes into model.config."}
    )
    lr_scheduler: Optional[str] = field(
        default="linear", metadata={"help": f"Which lr scheduler to use."}
    )

batch_size = 4
num_train_epochs = 8
# Show the training loss with every epoch
logging_steps = len(ds["train"]) // batch_size
model_name = checkpoint.split("/")[-1]

training_args = Seq2SeqTrainingArguments(
    output_dir='output_dir/'+model_name,
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=num_train_epochs,
    predict_with_generate=True,
    do_train=True,
    do_eval=True,
    # fp16=True, #change to bf16=True for XPU
    # push_to_hub=True,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=ds['train'],
    eval_dataset=ds['validation'],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.evaluate()
