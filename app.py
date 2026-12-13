from indexing import doc_ingestion_func, text_splitter_func, vector_store_func
from retriever import retriever_func
from augmentation import prompt_gen_func
from generation import generation_func
from utility import extract_video_id
import streamlit as st


### MAIN CODE ###
def main():
    st.header("You Tube Chat System")

    if "indexed_video_link" not in st.session_state:
        st.session_state.indexed_video_link = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    if "messages" not in st.session_state:
        st.session_state.messages= []

    video_link = st.text_input("Enter Youtube Video link")

    llm_model = st.selectbox(
        "Select Model:- ",
        ["gemini-2.5-flash", "gemini-3-flash",
         "gemini-3.5-flash", "gemini-4-hydrogen",
         "gemini-4-carbon"])

    # question = st.text_input("User question")

    # Indexing
    if st.button("Index Video"):
        video_id = extract_video_id(video_link)

        if not video_id:
            st.error("Invalid YouTube URL")
            return

        try:
            st.session_state.retriever = None
            st.session_state.indexed_video_link = None
            st.session_state.messages = []

            with st.spinner("Processing video..."):
                # Indexing functions
                transcript = doc_ingestion_func(video_id)
                chunks = text_splitter_func(transcript)
                vector_stores = vector_store_func(chunks)
                retriever = retriever_func(vector_stores)
                st.session_state.transcript = transcript
                st.session_state.chunks = chunks
                st.session_state.vector_stores = vector_stores
                st.session_state.retriever = retriever
                st.session_state.indexed_video_link = video_link
            st.success("Video indexed successfully!")
        except Exception as e:
            st.error(f"Indexing failed: {e}")

    # Check whether current URL matches indexed URL
    is_indexed = (
        st.session_state.retriever is not None
        and st.session_state.indexed_video_link == video_link
    )

    if st.session_state.indexed_video_link and not is_indexed:
        st.warning("Video URL changed. Please index the new video.")

    # Chat Interface
    if is_indexed:
        st.divider()
        st.subheader("Chat with You Tube Video")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        question = st.chat_input(
            "Ask anything about this video"
        )

        if question:
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            try:
                with st.spinner("Generating answer..."):
                    relevant_docs = st.session_state.retriever.invoke(
                        question
                    )

                    prompt = prompt_gen_func(
                        question,
                        relevant_docs
                    )

                    answer = generation_func(
                        prompt,
                        llm_model
                    )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })
                with st.chat_message("assistant"):
                    st.write(answer)
            except Exception as e:
                st.error(f"Error generating answer: {e}")


if __name__ == "__main__":
    main()

