
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
import torch
from torch.utils.data import TensorDataset, DataLoader, SequentialSampler, RandomSampler
from transformers import BertForSequenceClassification, DistilBertTokenizer, DistilBertForSequenceClassification, AdamW,get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn import metrics
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

model_name = "distilbert-base-uncased"  # faster
tokenizer = DistilBertTokenizer.from_pretrained(model_name, do_lower_case=True)


model = DistilBertForSequenceClassification.from_pretrained(model_name)
model.load_state_dict(torch.load('model.pt'))

MAX_LEN = 30
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # train on gpu if available
print("Using device {}.\n".format(device))
def process_data(df,out,tokenizer, max_len=30):
    """
    Process the data to feed into the pretrained model
    """
    data_processed = tokenizer.batch_encode_plus(df, pad_to_max_length=True, truncation=True,
                                                 add_special_tokens=True, return_attention_mask=True,
                                                 max_length=max_len, return_tensors='pt')
    input_ids_train = data_processed["input_ids"]
    attention_mask_train = data_processed["attention_mask"]
    output_train = torch.tensor(out)
    return input_ids_train, attention_mask_train, output_train

test_df="Donald Trump spent a good portion of his day at his golf club, marking the 84th day he s done so since taking the oath of office. It must have been a bad game because just after that, Trump lashed out at FBI Deputy Director Andrew McCabe on Twitter following a report saying McCabe plans to retire in a few months. The report follows McCabe s testimony in front of congressional committees this week, as well as mounting criticism from Republicans regarding the Russia probe.So, naturally, Trump attacked McCabe with a lie. How can FBI Deputy Director Andrew McCabe, the man in charge, along with leakin  James Comey, of the Phony Hillary Clinton investigation (including her 33,000 illegally deleted emails) be given $700,000 for wife s campaign by Clinton Puppets during investigation?  Trump tweeted."
out = 0

input_ids_test, attention_mask_test, output_test = process_data(test_df,out, tokenizer, max_len=MAX_LEN)

with torch.no_grad():
    input_ids_test = input_ids_test.to(device)
    attention_mask_test = attention_mask_test.to(device)
    outputs = model(input_ids_test, attention_mask_test)
    logits = outputs.logits  # output[0] #[batch_size, num_classes]
    batch_logits = logits.detach().cpu().numpy()  # shape: [batch_size, num_classes]
    print(batch_logits)
    preds = np.argmax(batch_logits, axis=1)
    print(preds)
    print(preds[0])

    if preds[0]==1:

        print("fake")
    else:
        print("True")


