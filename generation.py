from langchain_google_genai import GoogleGenerativeAI

def generation_func(prompt, model="gemini-2.5-flash"):
    llm = GoogleGenerativeAI(
        model=model,
        temperature=0.2
    )
    answer = llm.invoke(prompt)
    return answer
