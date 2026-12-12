from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, GoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from urllib.parse import urlparse, parse_qs
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import streamlit as st
import re

load_dotenv()

# Youtube video ID extraction
def extract_video_id(url: str):
    parsed_url = urlparse(url)
    if parsed_url.hostname in ('youtu.be', 'www.youtu.be'):
        return parsed_url.path.lstrip('/')

    if parsed_url.hostname in ('youtube.com', 'www.youtube.com',
                               'm.youtube.com'):
        if parsed_url.path == '/watch':
            query_params = parse_qs(parsed_url.query)
            return query_params.get('v', [None])[0]

        match = re.match(r'^/(?:embed|v)/([^/?]+)', parsed_url.path)
        if match:
            return match.group(1)
    return None

# Document Indigestion
def doc_ingestion(video_id):
    ytt_api = YouTubeTranscriptApi()
    try:
        transcript_list = ytt_api.fetch(video_id, languages=["en"],
                                        preserve_formatting=False)
        transcript = "".join(chunk.text for chunk in transcript_list)
        return transcript
    except TranscriptsDisabled:
        raise "No captions available for this video"

# Text Splitter
def text_splitter(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.create_documents([text])
    return chunks

# Vector Store
def vector_store(chunks):
    embedding = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    vector_stores = FAISS.from_documents(
        chunks,
        embedding
    )
    return vector_stores

### MAIN CODE ###
st.header("You Tube Chat System Indexing")
input = st.input("Please enter link of youtube...")
video_id1 = "Xhor7LSt60M" # This video is for AC Milan vs Sunderland football match
video_id = "Gfr50f6ZBvo" # This video is a podcast of Lex Fridman
transcript = doc_ingestion(video_id)
chunks = text_splitter(transcript)
vector_stores = vector_store(chunks)
print(vector_stores)
