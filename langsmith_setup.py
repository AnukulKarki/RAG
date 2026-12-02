import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable
from langsmith.run_trees import RunTree
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"


@traceable(name="basic_chaining")
def demo_basic_tracing():
    """Basic langsmith tracing."""

    llm = ChatGroq(model="openai/gpt-oss-20b")
    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in one sentence."
    )

    chain = prompt | llm | StrOutputParser()

    print("Basic Tracing Demo:")
    print("Running chain with Langsmith tracing enabled...")

    result = chain.invoke({"topic":"machine learning"})

    print(f"Result: {result}")

    print("Check Langsmith dashboard for trace details.")


@traceable(name="named_runs_demo", tags=["production", "summarization"])
def demo_named_runs():
    """Name your runs for easier identification."""

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

    prompt = ChatPromptTemplate.from_template("Summarize: {text}")

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "text":"Langsmith provides observbability for LLM applications."
    })
    print("\n Langchain Named")
    print(f"Result: {result}")
    print("Run tagged with 'Production",'Summarization')


@traceable(name="trace_with_metadata_demo", tags=["metadata", "filtering"])
def demo_trace_with_metadata(user_id:str , request_type:str):
    """Add metadata to fraces for filtering"""

    llm = ChatGroq(model="openai/gpt-oss-20b")

    #Metadata is automatically captured
    result = llm.invoke(f"Hello from user {user_id}")
    print(result.content)

    return result.content

if __name__ == "__main__":
    demo_basic_tracing()
    demo_named_runs()
    demo_trace_with_metadata(user_id="user_123", request_type="greeting")