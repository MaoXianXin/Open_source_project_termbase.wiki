# 中文术语提取

## 数据准备环节

![](https://maoxianxin1996.oss-accelerate.aliyuncs.com/ai/20220126164156.png)

先审核上面的术语，流程文档在[这里](https://github.com/MaoXianXin/Open_source_project_termbase/wiki/%E6%9C%AF%E8%AF%AD%E5%AE%A1%E6%A0%B8%E6%B3%A8%E6%84%8F%E4%BA%8B%E9%A1%B9)，审核完成之后，需要先转换成 csv 格式

这里用到了这个[仓库](https://github.com/MaoXianXin/mdtable2csv)，克隆到本地，然后把要转化的 xxx.md 放到该仓库目录下，再执行下面的指令

```
cd /home/csdn/Downloads/Github_repo/mdtable2csv
./mdtable2csv out_file.md
```

得到转换后的 csv 文件，我们需要确认下没有问题，同时删除索引、术语、查询频次三个字段

接下来对得到的 csv 文件，每个术语解释样本进行切分，每个字符串的长度设置为 45

```
import pandas as pd

csv = pd.read_csv('/home/csdn/Downloads/Github_repo/mdtable2csv/0.csv')
csv_list = list(csv['desc'])

sentence_list = []
for sentence in csv_list:
    count = int(len(sentence) / 45)
    for i in range(count):
        if i != count - 1:
            sentence_list.append(sentence[i * 45:(i + 1) * 45])
        else:
            sentence_list.append(sentence[(i + 1) * 45:])

f = open("k.txt", "w")

for line in sentence_list:
    f.write(line + '\n')
f.close()
```

把切分后得到的 k.txt 导入 Label Studio 进行数据标注，再导出 json 格式，如下图所示

![](https://maoxianxin1996.oss-accelerate.aliyuncs.com/ai/20220126171834.png)

再转化成模型训练所需要的 json 格式，执行下面的指令即可

```
import json

with open('train1.json', 'r') as f:
    d = json.load(f)

with open('test_data.json', 'w', encoding='utf-8') as json_file:
    for task in d:
        dict_one = {}
        tech_dict = {}
        dict_one['text'] = task['text']

        try:
            for label in task['label']:
                if label['labels'][0] not in tech_dict.keys():
                    tech_dict[label['labels'][0]] = {label['text']: [[label['start'], label['end'] - 1]]}
                elif label['labels'][0] in tech_dict.keys():
                    if label['text'] not in tech_dict[label['labels'][0]].keys():
                        tech_dict[label['labels'][0]][label['text']] = [[label['start'], label['end'] - 1]]
                    else:
                        tech_dict[label['labels'][0]][label['text']].append([label['start'], label['end'] - 1])
            dict_one['label'] = tech_dict

            json_str = json.dumps(dict_one)
            json.dump(dict_one, json_file, ensure_ascii=False)
            json_file.write('\n')
        except KeyError:
            pass
```

## 模型训练环节

需要先克隆这个[仓库](https://github.com/MaoXianXin/CLUENER2020/tree/main)，一些配置文件也需要修改，往下面的 labels 和 label2id 添加新的实体类别 tech

![](https://maoxianxin1996.oss-accelerate.aliyuncs.com/ai/20220126172518.png)

此处使用的是 BERT-LSTM-CRF 模型，都准备好之后，就可以执行下面的指令开始训练了

```
python run.py
```

# 英文术语提取

链接：https://pan.baidu.com/s/1R3KrzSf8jAnf_QZSz6YfGQ 
提取码：mhoh

用到的数据 cs.AI.csv 来上方的百度网盘下载

第一步是把包含某个关键词的句子筛选出来

```
import spacy
import pandas as pd
import json
from itertools import groupby

# Download spaCy models:
models = {
    'en_core_web_sm': spacy.load("en_core_web_sm"),
    'en_core_web_lg': spacy.load("en_core_web_lg")
}


# This function converts spaCy docs to the list of named entity spans in Label Studio compatible JSON format:
def doc_to_spans(doc):
    tokens = [(tok.text, tok.idx, tok.ent_type_) for tok in doc]
    results = []
    entities = set()
    for entity, group in groupby(tokens, key=lambda t: t[-1]):
        if not entity:
            continue
        group = list(group)
        _, start, _ = group[0]
        word, last, _ = group[-1]
        text = ' '.join(item[0] for item in group)
        end = last + len(word)
        results.append({
            'from_name': 'label',
            'to_name': 'text',
            'type': 'labels',
            'value': {
                'start': start,
                'end': end,
                'text': text,
                'labels': [entity]
            }
        })
        entities.add(entity)

    return results, entities


# Now load the dataset and include only lines containing "regression ":
df = pd.read_csv('/home/csdn/Downloads/Tensorflow_tutorial/spaCy/domain/cs.AI.csv')
df = df[df['abstract'].str.contains("regression ", na=False)]
print(df.head())
texts = df['abstract']

# Prepare Label Studio tasks in import JSON format with the model predictions:
entities = set()
tasks = []
for text in texts:
    predictions = []
    for model_name, nlp in models.items():
        doc = nlp(text)
        spans, ents = doc_to_spans(doc)
        entities |= ents
        predictions.append({'model_version': model_name, 'result': spans})
    tasks.append({
        'data': {'text': text},
        'predictions': predictions
    })

# Save Label Studio tasks.json
print(f'Save {len(tasks)} tasks to "tasks.json"')
with open('tasks.json', mode='w') as f:
    json.dump(tasks, f, indent=2)

# Save class labels as a txt file
print('Named entities are saved to "named_entities.txt"')
with open('named_entities.txt', mode='w') as f:
    f.write('\n'.join(sorted(entities)))
```

筛选出来之后，把 tasks.json 导入 Label Studio，然后对属于技术名词的短语进行标注 TECH

在导入之前，我们需要先启动 Label Studio

```
cd ~/Downloads/Github_repo/Custom_NER_Spacy3
sudo docker run -it -p 8080:8080 -v `pwd`/mydata:/label-studio/data heartexlabs/label-studio:latest
```

然后导出 .conll 格式，再转换成 .spacy 格式

导出 .conll 格式之后，需要替换导出文件第一行如下

```
-DOCSTART- -X- O O
```

```
spacy convert ./corpus/tech_term.conll -c conll ./corpus/
```

接下来初始化 base_config.cfg，内容填充如下

```
# This is an auto-generated partial config. To use it with 'spacy train'
# you can run spacy init fill-config to auto-fill all default settings:
# python -m spacy init fill-config ./base_config.cfg ./config.cfg
[paths]
train = null
dev = null

[system]
gpu_allocator = null

[nlp]
lang = "en"
pipeline = ["tok2vec","ner"]
batch_size = 1000

[components]

[components.tok2vec]
factory = "tok2vec"

[components.tok2vec.model]
@architectures = "spacy.Tok2Vec.v2"

[components.tok2vec.model.embed]
@architectures = "spacy.MultiHashEmbed.v2"
width = ${components.tok2vec.model.encode.width}
attrs = ["ORTH", "SHAPE"]
rows = [5000, 2500]
include_static_vectors = false

[components.tok2vec.model.encode]
@architectures = "spacy.MaxoutWindowEncoder.v2"
width = 96
depth = 4
window_size = 1
maxout_pieces = 3

[components.ner]
factory = "ner"

[components.ner.model]
@architectures = "spacy.TransitionBasedParser.v2"
state_type = "ner"
extra_state_tokens = false
hidden_width = 64
maxout_pieces = 2
use_upper = true
nO = null

[components.ner.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = ${components.tok2vec.model.encode.width}

[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = ${paths.train}
max_length = 0

[corpora.dev]
@readers = "spacy.Corpus.v1"
path = ${paths.dev}
max_length = 0

[training]
dev_corpus = "corpora.dev"
train_corpus = "corpora.train"

[training.optimizer]
@optimizers = "Adam.v1"

[training.batcher]
@batchers = "spacy.batch_by_words.v1"
discard_oversize = false
tolerance = 0.2

[training.batcher.size]
@schedules = "compounding.v1"
start = 100
stop = 1000
compound = 1.001

[initialize]
vectors = ${paths.vectors}
```

再执行下面的命令对配置文件进行补全操作

```
python -m spacy init fill-config ./base_config.cfg ./config.cfg
```

最后开始 NER 模型训练

```
python -m spacy train config.cfg --output ./output --paths.train ./corpus/tech_term.spacy --paths.dev ./corpus/tech_term.spacy --gpu-id 0
```

对训练好的模型进行预测

```
import spacy
from spacy import displacy
import pandas as pd

df = pd.read_csv('/home/csdn/Downloads/Tensorflow_tutorial/spaCy/domain/cs.AI.csv')
df = df[df['abstract'].str.contains("regression ", na=False)]
print(df.head())
text = df['abstract'][4].replace('\n', ' ').strip()

nlp = spacy.load("./output/model-best")
doc = nlp(text)
displacy.serve(doc, style="ent")
```

ml-backend server 验证:

```
curl -X GET http://localhost:9090/health
```

创建一个新的 Label Studio 工程

```
label-studio start my_project
```

https://labelstud.io/tutorials/sklearn-text-classifier.html

https://labelstud.io/guide/install.html#Install-with-pip

创建 model.py 文件

```
import pickle
import os
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

from label_studio_ml.model import LabelStudioMLBase


class SimpleTextClassifier(LabelStudioMLBase):

    def __init__(self, **kwargs):
        # don't forget to initialize base class...
        super(SimpleTextClassifier, self).__init__(**kwargs)

        # then collect all keys from config which will be used to extract data from task and to form prediction
        # Parsed label config contains only one output of <Choices> type
        assert len(self.parsed_label_config) == 1
        self.from_name, self.info = list(self.parsed_label_config.items())[0]
        assert self.info['type'] == 'Choices'

        # the model has only one textual input
        assert len(self.info['to_name']) == 1
        assert len(self.info['inputs']) == 1
        assert self.info['inputs'][0]['type'] == 'Text'
        self.to_name = self.info['to_name'][0]
        self.value = self.info['inputs'][0]['value']

        if not self.train_output:
            # If there is no trainings, define cold-started the simple TF-IDF text classifier
            self.reset_model()
            # This is an array of <Choice> labels
            self.labels = self.info['labels']
            # make some dummy initialization
            self.model.fit(X=self.labels, y=list(range(len(self.labels))))
            print('Initialized with from_name={from_name}, to_name={to_name}, labels={labels}'.format(
                from_name=self.from_name, to_name=self.to_name, labels=str(self.labels)
            ))
        else:
            # otherwise load the model from the latest training results
            self.model_file = self.train_output['model_file']
            with open(self.model_file, mode='rb') as f:
                self.model = pickle.load(f)
            # and use the labels from training outputs
            self.labels = self.train_output['labels']
            print('Loaded from train output with from_name={from_name}, to_name={to_name}, labels={labels}'.format(
                from_name=self.from_name, to_name=self.to_name, labels=str(self.labels)
            ))

    def reset_model(self):
        self.model = make_pipeline(TfidfVectorizer(ngram_range=(1, 3)), LogisticRegression(C=10, verbose=True))

    def predict(self, tasks, **kwargs):
        # collect input texts
        input_texts = []
        for task in tasks:
            input_texts.append(task['data'][self.value])

        # get model predictions
        probabilities = self.model.predict_proba(input_texts)
        predicted_label_indices = np.argmax(probabilities, axis=1)
        predicted_scores = probabilities[np.arange(len(predicted_label_indices)), predicted_label_indices]
        predictions = []
        for idx, score in zip(predicted_label_indices, predicted_scores):
            predicted_label = self.labels[idx]
            # prediction result for the single task
            result = [{
                'from_name': self.from_name,
                'to_name': self.to_name,
                'type': 'choices',
                'value': {'choices': [predicted_label]}
            }]

            # expand predictions with their scores for all tasks
            predictions.append({'result': result, 'score': score})

        return predictions

    def fit(self, completions, workdir=None, **kwargs):
        input_texts = []
        output_labels, output_labels_idx = [], []
        label2idx = {l: i for i, l in enumerate(self.labels)}

        for completion in completions:
            # get input text from task data
            print(completion)
            if completion['annotations'][0].get('skipped') or completion['annotations'][0].get('was_cancelled'):
                continue

            input_text = completion['data'][self.value]
            input_texts.append(input_text)

            # get an annotation
            output_label = completion['annotations'][0]['result'][0]['value']['choices'][0]
            output_labels.append(output_label)
            output_label_idx = label2idx[output_label]
            output_labels_idx.append(output_label_idx)

        new_labels = set(output_labels)
        if len(new_labels) != len(self.labels):
            self.labels = list(sorted(new_labels))
            print('Label set has been changed:' + str(self.labels))
            label2idx = {l: i for i, l in enumerate(self.labels)}
            output_labels_idx = [label2idx[label] for label in output_labels]

        # train the model
        self.reset_model()
        self.model.fit(input_texts, output_labels_idx)

        # save output resources
        model_file = os.path.join(workdir, 'model.pkl')
        with open(model_file, mode='wb') as fout:
            pickle.dump(self.model, fout)

        train_output = {
            'labels': self.labels,
            'model_file': model_file
        }
        return train_output
```

创建 ML backend

```
label-studio-ml init my_backend

指定 script 路劲
label-studio-ml init my_backend --script /path/to/my/script.py
```

执行 backend server, 开发模式

```
label-studio-ml start my_backend
```

The server started on `http://localhost:9090` and outputs logs in console

执行 backend server, 生产模式

```
cd my_backend/
docker-compose up
```



Label Interface 设置

```
<View>
  <Text name="news" value="$text"/>
  <Choices name="topic" toName="news">
    <Choice value="Politics"/>
    <Choice value="Technology"/>
    <Choice value="Sport"/>
    <Choice value="Weather"/>
  </Choices>
</View>
```

