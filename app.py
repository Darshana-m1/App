from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


#creating my prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are helpful assistant. please respond to the question asked"),
        ("user", "Question:{question}")
    ]
)

#Streamlit framework
st.title("My GPT")
input_text = st.text_input("What question do you have in the mind : ")

#Ollama Framework along with gemma2:2b LLM Model
llm = Ollama(model="gemma2:2b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser


#GPT output
if input_text:
    st.write(chain.invoke({"question": input_text}))