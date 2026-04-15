import time

from agents import build_search_agent, build_scrape_agent, writer_chain, critic_chain
from tools import web_search, web_scrape 

from rich import print   

def research_pipeline(topic: str)->dict:

    state={}
    
    # search agent 
    print("search agent working ===================================")
    print("========================================================\n\n")

    search_agent=build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })
    state["search_results"] = search_result['messages'][-1].content

    print("\n search result\n ",state['search_results'])

    time.sleep(2)

    # scrape agent 
    print("scrape agent working ===================================")
    print("========================================================\n\n")

    reader_agent = build_scrape_agent()

    # Pass a more direct instruction
    scrape_query = (
        f"I have these search results about '{topic}':\n{state['search_results'][:1000]}\n"
        "Identify the single best URL from these results and use the 'web_scrape' tool on it now. "
        "Do not suggest URLs; you must actually scrape one."
    )

    reader_result = reader_agent.invoke({"messages": [("user", scrape_query)]})

    # Extracting the tool output or the final message
    state['scraped_content'] = reader_result['messages'][-1].content



    print("\nscraped content: \n", state['scraped_content'])

    time.sleep(2)


    research_combine=(
        f"search results: \n{state['search_results']}\n\n"
        f"scraped content: \n{state['scraped_content']}\n\n"
    )

    # writer chain
    print("writer chain working ===================================")
    print("========================================================\n\n")
    state['writer_result']= writer_chain.invoke({
        "topic": topic,
        "research": research_combine
    })

    print("\nfinal report: \n", state['writer_result'])

    # critic chain
    print("critic chain working ===================================\n\n")
    print("========================================================\n\n")
    state['critic_result']= critic_chain.invoke({
        "report": state['writer_result']
    })
    print("\ncritic result: \n", state['critic_result'])

    return state



if __name__=="__main__":
    topic=input("Enter a research topic: ")

    research_pipeline(topic)