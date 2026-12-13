from langchain_core.prompts import PromptTemplate

def prompt_gen_func(query, relevant_docs):
    template = PromptTemplate(
        template="""
            You are helpful assistant.
            Answer only from the provided transcript context.
            If the context is insufficient, just say you don't know.

            {context}
            Question: {question}
            """,
        input_variables=["context", "question"]
    )

    context_text = "\n\n".join(doc.page_content for doc in relevant_docs)

    prompt_temp = template.invoke({"context":context_text, "question":query})
    return prompt_temp
