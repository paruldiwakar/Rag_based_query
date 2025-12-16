import streamlit as st
from langchain_helper import get_few_shots_db_chain

st.title("AtliQ T shirts: Databasr Q&A 👗")

question = st.text_input("Question:")

if question:
    chain = get_few_shots_db_chain()
    answer = chain.run(question)

    st.header("Answer:")
    st.write(answer)
    