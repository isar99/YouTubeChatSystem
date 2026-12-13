from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()


# Document Indigestion
def doc_ingestion_func(video_id):
    ytt_api = YouTubeTranscriptApi()
    try:
        transcript_list = ytt_api.fetch(video_id, languages=["en"])
        transcript = "".join(chunk.text for chunk in transcript_list)
        return transcript
    except TranscriptsDisabled as e:
        raise RuntimeError(
            "No captions available for this video"
        ) from e

# Text Splitter
def text_splitter_func(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.create_documents([text])
    return chunks

# Vector Store
def vector_store_func(chunks):
    embedding = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    vector_stores = FAISS.from_documents(
        chunks,
        embedding
    )
    return vector_stores
