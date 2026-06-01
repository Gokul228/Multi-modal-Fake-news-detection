from flask import Flask, render_template, url_for, request
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, SequentialSampler, RandomSampler
from transformers import BertForSequenceClassification, DistilBertTokenizer, DistilBertForSequenceClassification, AdamW,get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn import metrics
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score


app = Flask(__name__)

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


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predict', methods=['POST'])
def predict():


    if request.method == 'POST':
        comment = request.form['comment']
        test_df = comment
        out = 0

        input_ids_test, attention_mask_test, output_test = process_data(test_df, out, tokenizer, max_len=MAX_LEN)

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

            if preds[0] == 1:

                print("fake")
            else:
                print("True")
    return render_template('result.html', prediction=preds[0])







if __name__ == '__main__':
    app.run(debug=True)
