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

fake_df = pd.read_csv("TData/Fake.csv")
true_df = pd.read_csv("TData/True.csv")

print(fake_df.head())
print(true_df.head())

fake_df["output"] = 0
true_df["output"] = 1

df = fake_df.append(true_df).sample(frac=1).reset_index(drop=True)  # shuffle data after append

# check the number of rows and columns in the training set
print("Number of data examples: {} \n".format(df.shape[0]))
print("Number of data columns: {} \n".format(df.shape[1]))

print(df.head())

# pre processing


missing_values_count = df.isnull().sum()  # we get the number of missing data points per column
print("Number of missing data points per column:\n")
print(missing_values_count)

df.dropna(inplace=True)  # drop the empty rows

print(df.subject.value_counts(normalize=True))

info_per_class = df.groupby(["output", "subject"]).size()
print(info_per_class)

counts = df["output"].value_counts()

class_labels = ["fake", "true"]

counts_per_class = [counts[0], counts[1]]

# counts.plot(kind='barh')

plt.figure(figsize=(10, 10))
plt.pie(counts_per_class, labels=class_labels, autopct='%1.1f%%')
plt.show()

df["title_length"] = df["title"].apply(lambda x: len(x.split()))
df["text_length"] = df["text"].apply(lambda x: len(x.split()))
print(df.describe())

df["title_length"].hist(bins=40)
plt.xlabel("Number of Words")
plt.ylabel("Count")

plt.show()

df["is_duplicate"] = df.duplicated()
df[df["is_duplicate"] == True].count()

df.drop_duplicates(keep=False, inplace=True, ignore_index=True)
df.drop("is_duplicate", axis=1, inplace=True)
print("Number of data examples after dropping duplicates: {} \n".format(df.shape[0]))

# TRANNING DATA,VALIDATAION DATA ,TRAING DATA SPLIT

train_df, sub_df = train_test_split(df, stratify=df.output.values,
                                    random_state=42,
                                    test_size=0.2, shuffle=True)

validation_df, test_df = train_test_split(sub_df, stratify=sub_df.output.values,
                                          random_state=42,
                                          test_size=0.25, shuffle=True)

train_df.reset_index(drop=True, inplace=True)
validation_df.reset_index(drop=True, inplace=True)
test_df.reset_index(drop=True, inplace=True)

print("Train data: {} \n".format(train_df.shape))
print("Validation data: {} \n".format(validation_df.shape))
print("Test data: {} \n".format(test_df.shape))

model_name = "distilbert-base-uncased"  # faster
tokenizer = DistilBertTokenizer.from_pretrained(model_name, do_lower_case=True)

tokenizer

NUM_LABELS = 2
BATCH_SIZE = 32
MAX_LEN = 30
EPOCHS = 3
LEARNING_RATE = 1e-5


def process_data(df, tokenizer, max_len=30):
    """
    Process the data to feed into the pretrained model
    """
    data_processed = tokenizer.batch_encode_plus(df.title.values, pad_to_max_length=True, truncation=True,
                                                 add_special_tokens=True, return_attention_mask=True,
                                                 max_length=max_len, return_tensors='pt')
    input_ids_train = data_processed["input_ids"]
    attention_mask_train = data_processed["attention_mask"]
    output_train = torch.tensor(df.output.values)
    return input_ids_train, attention_mask_train, output_train


input_ids_train, attention_mask_train, output_train = process_data(train_df, tokenizer, max_len=MAX_LEN)
input_ids_val, attention_mask_val, output_val = process_data(validation_df, tokenizer, max_len=MAX_LEN)
input_ids_test, attention_mask_test, output_test = process_data(test_df, tokenizer, max_len=MAX_LEN)


def load_data(seq, mask, output, batch_size=32, use_train=True):
    """
    Load data into batches
    """
    data = TensorDataset(seq, mask, output)
    if use_train:
        sampler = RandomSampler(data)
    else:
        sampler = SequentialSampler(data)
    dl_data = DataLoader(data, sampler=sampler, batch_size=batch_size)
    return dl_data


dl_train = load_data(input_ids_train, attention_mask_train, output_train, batch_size=BATCH_SIZE)
dl_val = load_data(input_ids_val, attention_mask_val, output_val, batch_size=BATCH_SIZE, use_train=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # train on gpu if available
print("Using device {}.\n".format(device))
# model = BertForSequenceClassification.from_pretrained(model_name, num_labels=NUM_LABELS, output_hidden_states=False, output_attentions=False)
model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=NUM_LABELS,
                                                            output_hidden_states=False, output_attentions=False)
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)  # Default optimization
# Learning rate scheduling is applied after optimizer’s update to adjust the learning rate based on the number of epochs.
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=len(
    dl_train) * EPOCHS)  # number of batches * number of epochs


# print(model)


def count_parameters(model):
    ''' Count the total number of trainable parameters '''
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


num_params = count_parameters(model)
print("The model has total {} trainable parameters".format(num_params))


def eval_metric(predictions, labels):
    ''' Calculate average accuracy of the data samples '''
    max_predictions = predictions.argmax(axis=1, keepdim=True)  # [batch_size]
    avg_acc = round(accuracy_score(y_true=labels.to('cpu').tolist(), y_pred=max_predictions.detach().cpu().numpy()),
                    2) * 100
    return avg_acc


def train_fn(model, train_loader, optimizer, device, scheduler, criterion=None):
    ''' Define the training function '''
    model.train()  # set the model on train mode
    total_loss, total_acc = 0, 0

    for batch in train_loader:
        batch = tuple(item.to(device) for item in batch)
        input_ids, input_mask, labels = batch
        optimizer.zero_grad()  # clear gradients from last batch
        outputs = model(input_ids, attention_mask=input_mask, labels=labels)  # get predictions
        #     loss = criterion(batch_y_pred, batch_y) # compute the loss
        loss = outputs.loss
        total_loss += loss.item()  # aggregate the losses
        loss.backward()  # compute the gradients
        optimizer.step()  # update the parameters
        scheduler.step()
        logits = outputs.logits
        total_acc += eval_metric(logits, labels)

    loss_per_epoch = total_loss / len(train_loader)
    acc_per_epoch = total_acc / len(train_loader)
    return loss_per_epoch, acc_per_epoch


def eval_fn(model, data_loader, device, criterion=None):
    ''' Define the evaluation function '''
    model.eval()  # set the model on eval mode
    total_loss, total_acc = 0, 0

    with torch.no_grad():  # do not need to update the parameters
        for batch in data_loader:
            batch = tuple(item.to(device) for item in batch)
            input_ids, input_mask, labels = batch
            outputs = model(input_ids, attention_mask=input_mask, labels=labels)  # get predictions
            #       loss = criterion(batch_y_pred, batch_y) # compute the loss
            loss = outputs.loss
            total_loss += loss.item()  # aggregate the losses
            logits = outputs.logits
            total_acc += eval_metric(logits, labels)

    loss_per_epoch = total_loss / len(data_loader)
    acc_per_epoch = total_acc / len(data_loader)
    return loss_per_epoch, acc_per_epoch


train_losses, validation_losses = [], []  # Store train and validation losses for plotting
train_accuracies, validation_accuracies = [], []
best_val_loss = float('inf')
#epoch = 3
for epoch in tqdm(range(EPOCHS), desc="Epoch"):
    train_loss_per_epoch, train_acc_per_epoch = train_fn(model, dl_train, optimizer, device, scheduler)
    val_loss_per_epoch, val_acc_per_epoch = eval_fn(model, dl_val, device)

    train_losses.append(train_loss_per_epoch)
    validation_losses.append(val_loss_per_epoch)
    train_accuracies.append(train_acc_per_epoch)
    validation_accuracies.append(val_acc_per_epoch)

    if val_loss_per_epoch < best_val_loss:
        best_val_loss = val_loss_per_epoch
        torch.save(model.state_dict(), 'model.pt')

    print("Epoch: {}, Train Loss: {:.4f}, Train Accuracy: {:.2f}%".format(epoch, train_loss_per_epoch,
                                                                          train_acc_per_epoch))
    print("Epoch: {}, Validation Loss: {:.4f}, Validation Accuracy: {:.2f}%\n".format(epoch, val_loss_per_epoch,
                                                                                      val_acc_per_epoch))


print("Loading the best trained model")
model.load_state_dict(torch.load('model.pt'))

with torch.no_grad():
    input_ids_test = input_ids_test.to(device)
    attention_mask_test = attention_mask_test.to(device)
    outputs = model(input_ids_test, attention_mask_test)
    logits = outputs.logits  # output[0] #[batch_size, num_classes]
    batch_logits = logits.detach().cpu().numpy()  # shape: [batch_size, num_classes]
    preds = np.argmax(batch_logits, axis=1)

print(classification_report(output_test, preds))
print("ROC AUC Score: {}".format(roc_auc_score(y_true=output_test, y_score=preds)))


def plot(predictions, labels):
  fig = plt.figure(figsize=(8, 8))
  ax = fig.add_subplot(1, 1, 1)
  cm = metrics.confusion_matrix(labels, predictions)
  cm = metrics.ConfusionMatrixDisplay(cm, display_labels=range(2))
  cm.plot(values_format='d', cmap='Greens', ax=ax)

plot(preds, output_test)