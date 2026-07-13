from langchain_chroma import Chroma
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community import document_compressors

Embedder = HuggingFaceEmbeddings(model='all-MiniLM-L6-v2',encode_kwargs={'normalize_embeddings': True})
VectorDB = Chroma(persist_directory='Applied_ML\\VecDB',embedding_function=Embedder)
Retriver = VectorDB.as_retriever(search_type='mmr',search_kwargs={"k":8,"fetch_k":15,"lambda_mult":0.5})

cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

RerankerMod = CrossEncoderReranker(model=cross_encoder,top_n=3)


FinalRetriever = ContextualCompressionRetriever(base_compressor=RerankerMod,base_retriever=Retriver)
Response = FinalRetriever.invoke("Suggest healthcare tips for diarrhoea")


Context =[]

for i,doc in enumerate(Response):
    src='Trusted Medical Source'
    focus=''
    content=''
    if 'source' in doc.metadata.keys():
        src = doc.metadata.get('source')
    if 'focus_area' in doc.metadata.keys():
        FocusArea= doc.metadata.get('focus_area')
    content = doc.page_content.strip()
    Block = f"Citation no. {i+1} \nSource : {src}"
    if focus!='':
        Block +=f'Focus Area : {focus}\n'
    Block +=f"Content : {content}"
    Context.append(Block)
print(Context[2])
    







