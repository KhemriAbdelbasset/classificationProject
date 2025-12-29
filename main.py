import streamlit as st
from EDA import app as EDA_app
from classification import app as class_app


with st.sidebar :
    st.title('Data Analysis')
    
    page = st.radio('Select a page',['EDA','Classification'])


if page == 'EDA' :
    EDA_app()
else :
    class_app()