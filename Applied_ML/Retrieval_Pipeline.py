from langchain_chroma import Chroma
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_ollama import ChatOllama


def ResponseGen(Q):
    Embedder = HuggingFaceEmbeddings(model='all-MiniLM-L6-v2',encode_kwargs={'normalize_embeddings': True})
    VectorDB = Chroma(persist_directory='Applied_ML\\VecDB',embedding_function=Embedder)
    Retriver = VectorDB.as_retriever(search_type='mmr',search_kwargs={"k":8,"fetch_k":15,"lambda_mult":0.5})
    cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    RerankerMod = CrossEncoderReranker(model=cross_encoder,top_n=3)
    FinalRetriever = ContextualCompressionRetriever(base_compressor=RerankerMod,base_retriever=Retriver)
    Retrieved = FinalRetriever.invoke(Q)

    Context =[]
    for i,doc in enumerate(Retrieved):
        src='Trusted Medical Source'
        focus=''
        content=''
        if 'source' in doc.metadata.keys():
            src = doc.metadata.get('source')
        if 'FocusArea' in doc.metadata.keys():
            focus= doc.metadata.get('FocusArea')
        content = doc.page_content.strip()
        Block = f"Citation no. {i+1} \nSource : {src}"
        if focus!='':
            Block +=f'\nFocus Area : {focus}\n'
        Block +=f"Content : {content}"
    Context.append(Block)
    Context = '\n\n'.join(Context)
    
    
    LLM = ChatOllama(model='llama3:8b',temperature=0)
    Query = f""" You are a HIGHLY precise, reliable and grounded Medical Assistant. You have to
    respond to the User's query using ONLY the provided Medical Information.
    IMPORTANT INSTRUCTIONS for generating the Response :-
    1. The answer generated should be completely grounded on the Medical Evidence provided.
    2.Provide the citation number for EACH and EVERY point mentioned in the answer
    MENTION the NAME of the SOURCE alongwith the CITATION NUMBER for EACH FACT IN RESPONSE.
    There should NOT be any unsupported claim in your answer.
    3. If the sufficient evidence to answer the Query is not present in the Context, then say "I could not find sufficient evidence in trusted Medical guidelines to safely answer this question".
    DO NOT attempt to guess the answer to the User's question if sufficient evidence is not present in the Context provided. 
    4. DO NOT suggest or recommend any specific medication dosage unless explicitly mentioned in the Context.
    5. If two or more sources disagree, then explicitly mention what each source states. (Like Source 1 states A, Source 2 states B)
    6. Mention a Confidence Score (out of 10) indicating how confident you are of the response  
    based on the provided context.  
    If the Confidence Score is less than 6/10, ONLY then say "I could not find strong evidence to answer the question" 
    User's Query :-
    {Q}

    CONTEXT :-
    {Context}
    """
    R=LLM.invoke(Query)
    return R.content




    







