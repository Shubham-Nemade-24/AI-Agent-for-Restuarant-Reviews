from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever


model = OllamaLLM(model="llama3.2")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in answering questions about a pizza restaurant."),
    ("human", """
Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
""")
])

chain = prompt | model

while True:
    print("\n\n-------------------------------------------------")
    question = input("Ask Question (Type q to quit): ")
    if question.lower() == 'q':
        break

    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)  