import pymupdf4llm, langchain
import pandas
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import time

t0=time.time()
DF = pandas.read_csv("C:\\Users\\Dhruv Mohan\\Desktop\\Spider_ML_Task2\\Applied_ML\\Data\\medquad.csv")

Medquad = []
for id, row in DF.iterrows():
    Question = row['question']
    Answer = row['answer']
    Src = row['source']
    Focus = row['focus_area']
    content = f"Question : {Question} \n Answer :{Answer}"
    Metadata = {"source":Src,"FocusArea":Focus,"RowNo":id}
    Doc = Document(page_content = content,metadata = Metadata)
    Medquad.append(Doc)
print(len(Medquad))


def LoadData(path):
    docMD = pymupdf4llm.to_markdown(path)
    headers = [('#', 'Header1'),('##','Header2'),('###','Header3'),('####','Header4'),('#####','Header5')]
    MDSplitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
    SplitDoc = MDSplitter.split_text(docMD)
    return SplitDoc

PDF1 = LoadData("C:\\Users\\Dhruv Mohan\\Desktop\\Spider_ML_Task2\\Applied_ML\\Data\\NICE Guidelines.pdf")
PDF2 = LoadData("C:\\Users\\Dhruv Mohan\\Desktop\\Spider_ML_Task2\\Applied_ML\\Data\\WHO Guidelines.pdf")
PDF3 = LoadData("C:\\Users\\Dhruv Mohan\\Desktop\\Spider_ML_Task2\\Applied_ML\\Data\\Nutrition Guidelines.pdf")

All_Chunks = Medquad + PDF1 + PDF2 + PDF3

print(time.time()-t0)

t1=time.time()
Embedder = HuggingFaceEmbeddings(model= 'all-MiniLM-L6-v2',
                                 encode_kwargs={'normalize_embeddings': True})

VectorDB = Chroma.from_documents(documents = All_Chunks, embedding = Embedder,persist_directory = './Applied_ML/VecDB')

print(time.time()-t1)



    


