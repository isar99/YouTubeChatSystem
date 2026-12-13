def retriever_func(vector_stores):
    retriever = vector_stores.as_retriever(search_type="similarity",
                                           search_kwargs={"k":4})
    return retriever
