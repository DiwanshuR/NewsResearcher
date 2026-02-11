from langchain_classic.chains.qa_with_sources.retrieval import RetrievalQAWithSourcesChain
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import pickle
import os
import time
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import streamlit as st
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from dotenv import load_dotenv
load_dotenv()

load_dotenv(dotenv_path=".env")

print("GROQ_API_KEY:", os.getenv("GROQ_APIKEY"))  # DEBUG LINE

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    api_key=os.getenv("GROQ_APIKEY")
)
st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")
st.set_page_config(page_title="NewsBot", page_icon="📈")


urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    if url.strip():     # update!! Only add if user actually types something
        urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_index"
main_placeholder = st.empty() # This is used to show status updates like "Processing..."


if process_url_clicked:
    # 1. Load Data update -> load data with browser headers
    # We need to add a User-Agent Header so the news sites think your Python script is a Chrome browser.
    loader = UnstructuredURLLoader(
        urls=urls,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/102.0.0.0 Safari/537.36"}
    )
    main_placeholder.text("Data Loading...Started...✅")
    data = loader.load()

    # Update!! DEBUG SEE what was actually scraped
    print(f"Scraped {len(data)} articles")
    if len(data) > 0:
        print(f"First 500 chars of article 1: {data[0].page_content[:500]}")

    # 2. Split Data
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000,
        chunk_overlap=200
    )
    main_placeholder.text("Text Splitter...Started...✅")
    docs = text_splitter.split_documents(data)

    # 3. Create Embeddings and Save to FAISS
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore_huggingface = FAISS.from_documents(docs, embeddings)
    main_placeholder.text("Embedding Vector Started Building...✅")
    time.sleep(2)

    # Save the FAISS index locally
    vectorstore_huggingface.save_local(file_path)
    main_placeholder.text("Process Completed! You can now ask questions.")
    st.success("Analysis Complete!")

query = main_placeholder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local(file_path, embeddings, allow_dangerous_deserialization=True)

        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())

        result = chain.invoke({"question": query}, return_only_outputs=True)
        # rsult is a dict {"answer" : "", "sources : []}

        # Display results
        st.header("Answer")
        st.write(result["answer"])

        # Display sources if available
        sources = result.get("sources", "")
        if sources:
            st.subheader("Sources:")
            sources_list = sources.split("\n")
            for source in sources_list:
                st.write(source)

# # to show chat history
# st.divider()
# st.subheader("Chat History")
# for message in st.session_state.memory.chat_memory.messages:
#     role = "User" if message.type == "human" else "Assistant"
#     st.markdown(f"**{role}:** {message.content}")