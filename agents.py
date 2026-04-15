import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langgraph.prebuilt import create_react_agent # Modern v1.0 standard
from tools import web_search, web_scrape
from langchain_core.rate_limiters import InMemoryRateLimiter

load_dotenv()

rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.1,  # 1 request every 10 seconds
    max_bucket_size=2         # Allow 2 quick bursts
)

# Use a high-performance, Groq-hosted model
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"), 
    model="llama-3.3-70b-versatile", 
    temperature=0,
    rate_limiter=rate_limiter
)

# Modern Agent Builders 
def build_search_agent():
    return create_react_agent(
        model=llm,
        tools=[web_search],
        prompt="You are a research agent. Use the search tool to find facts.",
       # rate_limiter=rate_limiter  # Apply rate limiting to the search agent
    )

def build_scrape_agent():
    return create_react_agent(
        model=llm,
        tools=[web_scrape],
        prompt="You are a data extraction agent. Scrape content from the provided URL.",
      #  rate_limiter=rate_limiter  # Apply rate limiting to the scrape agent
    )

#writer chain
writer_prompt=ChatPromptTemplate.from_messages([
    SystemMessage(content="You are an expert research assistant. You will be given a research question and some information from the web. Your task is to synthesize a concise and informative answer to the research question based on the provided information.You MUST write a report based ONLY on the research provided. If no research is provided, state that clearly—do not invent a template about climate change."),
    HumanMessage(
        """
"Write a detailed research report on the topic below.
Topic: {topic}
Research Gathered: {research}
 Structure the report as:
- Introduction
- Key findings (minimum three well-explained points)
- Conclusion
- Resources (list all the URLs found in the research)
Be detailed, factual, and professional."""
    )
])

writer_chain = writer_prompt | llm | StrOutputParser()
# critic chain
critic_prompt=ChatPromptTemplate.from_messages([
    SystemMessage(content="You are a sharp critical analyst. Your task is to evaluate the quality of a research report based on the research question and the information provided. You will identify any gaps, inaccuracies, or areas for improvement in the report."),
    HumanMessage(
        """"Critique the research report based on the following criteria:
report: {report}.
responds in this exact format:

 score: x / 10 

 strengths:
 -..........
 -..........

 areas to improve.  
    -..........
    -..........

one-line summary of the critique: ..........""")
])


critic_chain = critic_prompt | llm | StrOutputParser()


