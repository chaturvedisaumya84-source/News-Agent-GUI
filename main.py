import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_community.tools import DuckDuckGoSearchRun

# --- Page Configuration ---
# Sets the title and icon of the browser tab
st.set_page_config(page_title="News Digest Agent", page_icon="📰", layout="wide")

# --- Caching the Chain ---
# Streamlit reruns the script on every interaction. Caching prevents re-creating
# the entire chain each time, making it much more efficient.
@st.cache_resource
def get_summarization_chain():
    print("Creating summarization chain...") # This will only print on the first run
    
    # All the chain definition code from before is now inside this function
    llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
    search_tool = DuckDuckGoSearchRun()

    summarize_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert news analyst. Your goal is to provide a clear and concise summary of the key points from the provided text, which contains raw search results from the last two months. Format your output as a bulleted list."),
            ("human", "Please summarize the following information about the topic '{topic}':\n\n{search_results}"),
        ]
    )

    chain = (
        {
            "topic": RunnablePassthrough(),
            "search_results": RunnableLambda(
                lambda topic: f"Latest news about {topic} in the last 2 months"
            ) | search_tool
        }
        | summarize_template
        | llm
        | StrOutputParser()
    )
    return chain

# --- Sidebar for API Key ---
# A sidebar is a neat place to put configuration options
# st.sidebar.title("Configuration")
# st.sidebar.markdown("Enter your Groq API Key to enable the agent.")
# The `type="password"` hides the key as the user types it
# groq_api_key = st.sidebar.text_input("Groq API Key", type="password")

# --- Main App Interface ---
st.title("📰 Personal News Digest Agent")
st.markdown("Enter a topic below and the agent will search for recent news and provide a summary.")

# This creates a text box for the user to enter their topic
topic_input = st.text_input("What topic are you interested in today?", placeholder="e.g., 'Tata Motors' or 'latest AI developments'")

# This creates a button to run the agent
# REPLACE your old button logic with this new version
if st.button("Get News Digest"):
    # The app now checks for the secret, not user input.
    if 'GROQ_API_KEY' not in st.secrets:
        st.error("API Key is not configured for this app.")
        st.stop() # Stop the app if the key is missing
    elif not topic_input:
        st.warning("Please enter a topic to search for.", icon="📝")
    else:
        # The app securely sets the API key from the secrets you saved online.
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

        with st.spinner(f"🔍 Searching for news about '{topic_input}' and summarizing..."):
            try:
                chain = get_summarization_chain()
                summary = chain.invoke(topic_input)
                st.success("Summary Complete!")
                st.markdown("---")
                st.markdown(summary)
            except Exception as e:
                st.error(f"An error occurred: {e}", icon="🔥")