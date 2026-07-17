#                   SPIDER Machine Learning - Task 2

## Base ML 
For the base ML task, I implemented a ResNet (Residual Network) from scratch and trained it on the CIFAR-10 Dataset.
I built this ResNet using Pytorch and dataset used, was from Kaggle. 

### Design
My ResNet consists of 3 stages with 1 residual block per stage. 

**Architecture**

Stage 1 :-  Conv(64,64) -> BN -> Conv(64,64) -> Skip Connection -> ReLU -> O/p

Stage 2 :- Conv(64,128) -> BN -> Conv(128,128) -> Skip Connection -> ReLU -> O/p

Stage 3 :- Conv(128,256) -> BN -> Conv(256,256) -> Skip Connection -> ReLU -> O/p

Output of Stage 3 -> Global Average Pooling -> Linear(256,10)

**Data Preprocessing** 
Total Dataset size = 60000
Training dataset = 50000 
Testing dataset = 10000

Training dataset split into 2 parts :-

Training set = 45000
Validation set = 5000 

Test set  = 10000
Transforms used : RandomCrop, RandomHorizontalFlip, ToImage, ToDtype

**Training**
Loss function used : CrossEntropyLoss (Effective for Image classification)

Optimizer : Adam optimizer (Adaptive learning rate and faster training)

No. of EPOCHS = 20

Final Training Accuracy = 90.67%
Final Validation Accuracy = 86.8%
Final Testing Accuracy = 86.71%


## Applied_ML
For the Applied_ML task, I had to design a Health care Assistant that would respond to the user's query based on context provided. I implemented this using RAG pipeline connected with an LLM model.

I implemented this pipeline using Langchain framework, HuggingFace for embeddings, alongwith Ollama (for running LLM locally) and streamlit for making the UI. 


## Design

**Data References**
For the data, I have referred to the following :-
MedQuad Dataset (Kaggle)

WHO Guidelines for Hypertension

NICE Guidelines for Hypertension

Nutrition Guidelines

For embeddings I have used :-
Hugging Face model - all-MiniLM-L6-v2

Database - Chromadb

**Retrieval**
For retrieval, I have used two models.

Regular retriever - This will retrieve necesary chunks from the db (MMR search).

Cross Encoder Reranker - This specialized retriever is used to rerank the chunks received from the regular retriever and get the best 3 chunks out of them. Use of a Reranker is to provide highly accurate context and relevance to the user's query

*Prompting* :- The prompt given to the LLM is highly specific. It instructs the model to be grounded and stick to the context. In the answer generated each point is backed by citations and sources from the context (received from the retriever). 

*Confidence estimation* :-LLM has been instructed to analyze the context and the query and generate it's own confidence score before generating a response. IF and ONLY IF the confidence score of the LLM is greater than 6/10, it will show the response, otherwise it has been tuned to display -"I don't have strong evidence to answer to the query"

The above part ensures that a safe and grounded response is generated without any hallunications.

For the UI, I have used streamlit














