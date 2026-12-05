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
        "clarification_required",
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

    prompt = f"""
    You are an intent classification assistant.

    Identify what the user wants.

    Available intents:

    1. schedule_meeting:
        The user wants to schedule, arrange, or reschedule a meeting.

    2. create_reminder:
        The user wants to remember something or receive a reminder.

    3. search_documents:
        The user wants to search, find, or retrieve documents.

    4. clarification_required:
        The user's message is too vague or unclear to identify
        what action they want.

        Examples:
        - "Help me with something."
        - "I need to do something tomorrow."
        - "Can you take care of my work?"

        Use this intent when you cannot confidently determine
        which action the user wants.

    5. general_query:
        The user asks a general knowledge question or requests
        information that does not require meeting scheduling,
        reminder creation, or document retrieval.

    User message: {state["user_message"]}
    """

    response = structured_llm.invoke(prompt)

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


def clarification_required(state: AgentState):
    return {"response": "Please clarify what you would like me to do."}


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
builder.add_node("clarification_required", clarification_required)
builder.add_node("general_response", general_response)

builder.add_edge(START, "understand_request")

builder.add_conditional_edges(
    "understand_request",
    route_request,
    {
        "schedule_meeting": "schedule_meeting",
        "create_reminder": "create_reminder",
        "search_documents": "search_documents",
        "clarification_required": "clarification_required",
        "general_query": "general_response",
    },
)

builder.add_edge("schedule_meeting", END)
builder.add_edge("create_reminder", END)
builder.add_edge("search_documents", END)
builder.add_edge("clarification_required", END)
builder.add_edge("general_response", END)

graph = builder.compile()

# user_message = "Help me with something."
# user_message = "I need to do something tomorrow."
# user_message = "Can you take care of my work?"
# user_message = "Find my meeting notes from yesterday"
user_message = "Arrange a discussion with John"

result = graph.invoke({"user_message": user_message})

print(result)
