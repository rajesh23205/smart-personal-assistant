from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

load_dotenv()


# Define the expected output structure
class IntentResponse(BaseModel):
    intent: Literal[
        "schedule_meeting",
        "create_reminder",
        "search_documents",
        "general_query",
    ]


class AgentState(TypedDict):
    user_message: str
    intent: str
    response: str


# Initialize LLM
llm = ChatOpenAI(model="gpt-4.1-mini")

# Tell the LLM to return structured output
structured_llm = llm.with_structured_output(IntentResponse)


# Node 1: Identify user intent
def understand_request(state: AgentState):
    response = structured_llm.invoke(state["user_message"])

    return {"intent": response.intent}


# Node 2: Handle meeting requests
def schedule_meeting(state: AgentState):
    return {"response": "Meeting scheduling workflow will start."}


# Node 3: Handle reminder requests
def create_reminder(state: AgentState):
    return {"response": "Reminder creation workflow will start."}


# Node 4: Handle document requests
def search_documents(state: AgentState):
    return {"response": "Document search workflow will start."}


# Node 5: Handle general questions
def general_response(state: AgentState):
    return {"response": "I can help you with general questions."}


# Routing function
def route_request(state: AgentState):
    return state["intent"]


# Build graph
builder = StateGraph(AgentState)

builder.add_node("understand_request", understand_request)
builder.add_node("schedule_meeting", schedule_meeting)
builder.add_node("create_reminder", create_reminder)
builder.add_node("search_documents", search_documents)
builder.add_node("general_response", general_response)

builder.add_edge(START, "understand_request")

builder.add_conditional_edges(
    "understand_request",
    route_request,
    {
        "schedule_meeting": "schedule_meeting",
        "create_reminder": "create_reminder",
        "search_documents": "search_documents",
        "general_query": "general_response",
    },
)

builder.add_edge("schedule_meeting", END)
builder.add_edge("create_reminder", END)
builder.add_edge("search_documents", END)
builder.add_edge("general_response", END)

graph = builder.compile()

user_message = "Explain artificial intelligence"

result = graph.invoke({"user_message": user_message})

print(result)
