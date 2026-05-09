from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from google import genai
from tools import search_tool, wiki_tool, save_tool

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

client = genai.Client()

#llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")
#llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

system_prompt = """
You are a research assistant that will help generate a research paper.
Answer the user query and use necessary tools.
Wrap the output in this format and provide no other text\n{format_instructions}
""".format(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool, save_tool]

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=system_prompt
)

query = input("What can I help you research? ")

raw_response = agent.invoke({
    "messages": [HumanMessage(content=query)]
})

try:
    output = raw_response["messages"][-1].content

    # Anthropic may return a list of content blocks
    if isinstance(output, list):
        output = next((block["text"] for block in output if block.get("type") == "text"), "")

    structured_response = parser.parse(output)
    print(structured_response)
except Exception as e:
    print("Error parsing response:", e)
    print("Raw Response:", raw_response)