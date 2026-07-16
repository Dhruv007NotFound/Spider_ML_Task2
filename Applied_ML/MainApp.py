import streamlit as st
from Retrieval_Pipeline import ResponseGen
st.title(":red[MedAI]")

if "messages" not in st.session_state:
    st.session_state.messages=[]



if not st.session_state.messages:
    st.markdown(
    """
        <div style='text-align:center; padding-top:150px;'>
            <h1>Hello User 👋</h1>
            <p>MedAI - Your trustworthy healthcare assistant !!</p>
        </div>
        """,
        unsafe_allow_html=True
    )    
for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])


if query:= st.chat_input("Type query"):
    with st.chat_message('User'):
        st.write(f"Query : {query}")
    st.session_state.messages.append({'role':'User','content':query})

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            Ans= ResponseGen(query)
            st.subheader("Answer :")
            st.write(Ans)
            
    st.session_state.messages.append({'role':'assistant','content':Ans})